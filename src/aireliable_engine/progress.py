"""引擎通用进度上报基类。

把 7 个引擎各自抄写的 ``progress_reporter.py`` 通用部分收敛到 SDK：

    - SSE 帧构造（``make_frame`` / ``make_final_frame`` / ``make_error_frame``）
    - 平台任务上报桥接（``PlatformTaskReporter``：created → running → succeeded/failed）
    - 心跳帧、已完成帧、错误帧、耗时统计

引擎侧只保留**阶段常量**与**语义化方法**（如 ``emit_vae_decoding``），
不再重复实现帧字段与任务上报逻辑。

构造参数兼容两种既有形态（迁移时无需改调用点）：

    ProgressReporter(stream, task_id="")                    # TTS 类
    ProgressReporter(stream, task_reporter=reporter)        # 视频类

第二个位置参数既可以是 ``task_id``（str），也可以是
``PlatformTaskReporter``，基类自动识别。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from .sse import SSEStream, make_error_frame, make_final_frame, make_frame
from .task_reporter import PlatformTaskReporter, get_platform_task_reporter

logger = logging.getLogger(__name__)


class BaseProgressReporter:
    """进度上报基类。

    子类需要覆盖的只有心跳默认值（若与基类不同）：

    Attributes:
        heartbeat_progress: 心跳帧进度值
        heartbeat_stage: 心跳帧阶段名
        heartbeat_message: 心跳帧文案
        error_type: ``emit_error`` 的默认错误类型
    """

    heartbeat_progress: float = 0.50
    heartbeat_stage: str = "heartbeat"
    heartbeat_message: str = "处理中（心跳）"
    error_type: str = "engine_error"

    def __init__(
        self,
        stream: SSEStream,
        task_id: str = "",
        task_reporter: Optional[PlatformTaskReporter] = None,
    ):
        """初始化进度上报器。

        Args:
            stream: SSE 流
            task_id: 任务 ID（TTS 类形态；为空则不上报）
            task_reporter: 可选的 SDK 任务上报器（视频类形态）。
                为空时仅在设置 task_id 后由 ``init_task_reporter`` 懒获取。
        """
        # 兼容视频类形态：第二个位置参数传的是 PlatformTaskReporter
        if not isinstance(task_id, str):
            task_reporter = task_id
            task_id = ""

        self.stream = stream
        self._start_time: float = time.time()
        self._task_id: Optional[str] = task_id or None
        self._task_reporter: Optional[PlatformTaskReporter] = task_reporter

    # ===== 状态 =====

    @property
    def elapsed(self) -> float:
        """已用时（秒）。"""
        return time.time() - self._start_time

    @property
    def task_id(self) -> str:
        """当前任务 ID（未设置时为空串）。"""
        return self._task_id or ""

    def set_task_id(self, task_id: str) -> None:
        """设置任务 ID（视频类在 emit_start 时调用）。"""
        self._task_id = task_id or None

    # ===== SDK 任务上报 =====

    async def init_task_reporter(self) -> None:
        """异步初始化 SDK 任务上报器（捕获主 loop + 获取单例）。

        必须在 emit_* 方法之前调用（引擎 ``_infer_impl`` 入口）。
        失败不阻断推理。
        """
        if self._task_reporter is None and self._task_id:
            try:
                self._task_reporter = await get_platform_task_reporter()
            except Exception as e:
                logger.warning("init_task_reporter 失败（不阻断推理）: %s", e)

    async def report_created(
        self,
        request_summary: dict,
        variant: str = "",
        task_type: str = "",
    ) -> None:
        """上报任务创建到 gateway（status=queued）。"""
        if self._task_reporter and self._task_id:
            try:
                await self._task_reporter.report_created(
                    task_id=self._task_id,
                    request_summary=request_summary,
                    variant=variant,
                    task_type=task_type,
                )
            except Exception as e:
                logger.warning("report_created 失败（不阻断推理）: %s", e)

    def _fire_running(self, stage: str) -> None:
        """fire-and-forget 上报任务进入 running。"""
        if self._task_reporter and self._task_id:
            self._task_reporter.fire_report_running(self._task_id, stage=stage)

    def _fire_progress(self, progress: float, stage: str) -> None:
        """fire-and-forget 上报任务进度。"""
        if self._task_reporter and self._task_id:
            self._task_reporter.fire_report_progress(
                self._task_id, progress=progress, stage=stage,
            )

    def _fire_succeeded(self, result: dict) -> None:
        """fire-and-forget 上报任务成功。"""
        if self._task_reporter and self._task_id:
            self._task_reporter.fire_report_succeeded(self._task_id, result=result)

    def _fire_failed(self, error: dict) -> None:
        """fire-and-forget 上报任务失败。"""
        if self._task_reporter and self._task_id:
            self._task_reporter.fire_report_failed(self._task_id, error=error)

    # ===== 通用帧 =====

    def emit(self, progress: float, stage: str, **extra: Any) -> None:
        """发送一帧进度（线程安全）。"""
        frame = make_frame(progress, stage, **extra)
        self.stream.put_threadsafe(frame)
        self._fire_progress(progress, stage)

    async def emit_async(self, progress: float, stage: str, **extra: Any) -> None:
        """发送一帧进度（协程内调用）。"""
        frame = make_frame(progress, stage, **extra)
        await self.stream.put(frame)
        self._fire_progress(progress, stage)

    def emit_error(self, message: str, error_type: str = "") -> None:
        """发送错误帧，并上报任务失败。"""
        type_ = error_type or self.error_type
        frame = make_error_frame(message, type_)
        self.stream.put_threadsafe(frame)
        self._fire_failed({"type": type_, "message": message})

    def emit_heartbeat(self) -> None:
        """发送心跳帧（重置 gateway httpx read timeout）。

        视频 / 超分等分钟级任务在长时间无进度变化时，
        需要定期推送心跳帧，避免 gateway read timeout → 502。
        """
        self.emit(
            self.heartbeat_progress,
            self.heartbeat_stage,
            message=self.heartbeat_message,
            elapsed=self.elapsed,
        )

    async def emit_completed(
        self,
        result: dict,
        timing: Optional[dict] = None,
    ) -> None:
        """发送完成帧，并上报任务成功。

        Args:
            result: 结果字典（字段语义由各引擎决定）
            timing: 计时信息；默认仅 ``total_seconds``
        """
        if timing is None:
            timing = {"total_seconds": self.elapsed}
        frame = make_final_frame(result, timing)
        await self.stream.put(frame)
        self._fire_succeeded(result)

    def emit_completed_threadsafe(
        self,
        result: dict,
        timing: Optional[dict] = None,
    ) -> None:
        """发送完成帧（线程安全版本），并上报任务成功。"""
        if timing is None:
            timing = {"total_seconds": self.elapsed}
        frame = make_final_frame(result, timing)
        self.stream.put_threadsafe(frame)
        self._fire_succeeded(result)
