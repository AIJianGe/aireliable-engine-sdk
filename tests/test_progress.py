"""任务 71 P0-B：``BaseProgressReporter`` 单测。

覆盖：
    - 两种构造形态（task_id / task_reporter）
    - SSE 帧字段与 ``make_frame`` / ``make_final_frame`` / ``make_error_frame`` 一致
    - 心跳帧
    - 线程安全完成帧
    - 错误帧默认与自定义错误类型
    - ``PlatformTaskReporter`` 桥接（懒初始化 / created / running / progress / succeeded / failed）
"""

from __future__ import annotations

import pytest

from aireliable_engine.progress import BaseProgressReporter
from aireliable_engine.sse import make_error_frame, make_final_frame, make_frame


class FakeStream:
    """收集帧的假 SSE 流。"""

    def __init__(self) -> None:
        self.frames: list[dict] = []

    def put_threadsafe(self, frame: dict) -> None:
        self.frames.append(frame)

    async def put(self, frame: dict) -> None:
        self.frames.append(frame)


class FakeTaskReporter:
    """记录调用参数的假任务上报器。"""

    def __init__(self) -> None:
        self.created: list[dict] = []
        self.running: list[tuple[str, str]] = []
        self.progress: list[tuple[str, float, str]] = []
        self.succeeded: list[tuple[str, dict]] = []
        self.failed: list[tuple[str, dict]] = []

    async def report_created(self, task_id, request_summary=None, variant="", task_type=""):
        self.created.append({
            "task_id": task_id,
            "request_summary": request_summary,
            "variant": variant,
            "task_type": task_type,
        })
        return True

    def fire_report_running(self, task_id, stage="running"):
        self.running.append((task_id, stage))

    def fire_report_progress(self, task_id, progress, stage):
        self.progress.append((task_id, progress, stage))

    def fire_report_succeeded(self, task_id, result):
        self.succeeded.append((task_id, result))

    def fire_report_failed(self, task_id, error):
        self.failed.append((task_id, error))


class TestConstructor:
    """两种既有构造形态都必须兼容。"""

    def test_task_id_positional(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream, "task-1")
        assert reporter.task_id == "task-1"

    def test_task_reporter_positional(self):
        stream = FakeStream()
        fake = FakeTaskReporter()
        reporter = BaseProgressReporter(stream, fake)
        assert reporter.task_id == ""
        assert reporter._task_reporter is fake

    def test_task_reporter_keyword(self):
        stream = FakeStream()
        fake = FakeTaskReporter()
        reporter = BaseProgressReporter(stream, task_id="t", task_reporter=fake)
        assert reporter.task_id == "t"
        assert reporter._task_reporter is fake


class TestFrames:
    """帧字段必须与 SDK make_* 逐字段一致。"""

    def test_emit_matches_make_frame(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream)
        reporter.emit(0.42, "demo.stage", message="处理中", step=2)
        assert stream.frames == [make_frame(0.42, "demo.stage", message="处理中", step=2)]

    @pytest.mark.asyncio
    async def test_emit_async_matches_make_frame(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream)
        await reporter.emit_async(0.3, "demo.stage", message="异步")
        assert stream.frames == [make_frame(0.3, "demo.stage", message="异步")]

    def test_heartbeat_defaults(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream)
        reporter.emit_heartbeat()
        frame = stream.frames[0]
        assert frame["progress"] == 0.50
        assert frame["stage"] == "heartbeat"
        assert frame["message"] == "处理中（心跳）"
        assert "elapsed" in frame

    def test_heartbeat_override(self):
        class Custom(BaseProgressReporter):
            heartbeat_progress = 0.65
            heartbeat_stage = "video.heartbeat"
            heartbeat_message = "生成中（心跳）"

        stream = FakeStream()
        Custom(stream).emit_heartbeat()
        frame = stream.frames[0]
        assert frame["progress"] == 0.65
        assert frame["stage"] == "video.heartbeat"
        assert frame["message"] == "生成中（心跳）"

    def test_emit_error_default_type(self):
        stream = FakeStream()
        BaseProgressReporter(stream).emit_error("boom")
        assert stream.frames == [make_error_frame("boom", "engine_error")]

    def test_emit_error_custom_type(self):
        stream = FakeStream()
        BaseProgressReporter(stream).emit_error("boom", "tts_error")
        assert stream.frames == [make_error_frame("boom", "tts_error")]

    @pytest.mark.asyncio
    async def test_emit_completed_default_timing(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream)
        result = {"audio_url": "/output/a.wav"}
        await reporter.emit_completed(result)
        frame = stream.frames[0]
        assert frame["progress"] == 1.0
        assert frame["stage"] == "completed"
        assert frame["result"] == result
        assert set(frame["timing"]) == {"total_seconds"}
        assert frame["timing"]["total_seconds"] >= 0.0

    @pytest.mark.asyncio
    async def test_emit_completed_explicit_timing(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream)
        timing = {"total_seconds": 1.5, "fps": 24}
        await reporter.emit_completed({"video_url": "/output/v.mp4"}, timing)
        assert stream.frames == [make_final_frame({"video_url": "/output/v.mp4"}, timing)]

    def test_emit_completed_threadsafe(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream)
        result = {"ok": True}
        reporter.emit_completed_threadsafe(result, {"total_seconds": 2.0})
        assert stream.frames == [make_final_frame(result, {"total_seconds": 2.0})]


class TestTaskReporterBridge:
    """任务上报桥接：created → running → progress → succeeded / failed。"""

    @pytest.mark.asyncio
    async def test_lazy_init_and_report_created(self, monkeypatch):
        fake = FakeTaskReporter()

        async def _get():
            return fake

        monkeypatch.setattr("aireliable_engine.progress.get_platform_task_reporter", _get)

        stream = FakeStream()
        reporter = BaseProgressReporter(stream, "task-1")
        await reporter.init_task_reporter()
        assert reporter._task_reporter is fake

        await reporter.report_created({"prompt": "hi"}, variant="v1", task_type="tts")
        assert fake.created == [{
            "task_id": "task-1",
            "request_summary": {"prompt": "hi"},
            "variant": "v1",
            "task_type": "tts",
        }]

    @pytest.mark.asyncio
    async def test_init_failure_not_blocking(self, monkeypatch):
        async def _get():
            raise RuntimeError("gateway down")

        monkeypatch.setattr("aireliable_engine.progress.get_platform_task_reporter", _get)

        reporter = BaseProgressReporter(FakeStream(), "task-1")
        await reporter.init_task_reporter()
        assert reporter._task_reporter is None

    def test_progress_and_running(self):
        fake = FakeTaskReporter()
        reporter = BaseProgressReporter(FakeStream(), fake)
        reporter.set_task_id("t1")
        reporter._fire_running("start")
        reporter.emit(0.4, "stage")
        assert fake.running == [("t1", "start")]
        assert fake.progress == [("t1", 0.4, "stage")]

    def test_succeeded_and_failed(self):
        fake = FakeTaskReporter()
        reporter = BaseProgressReporter(FakeStream(), fake)
        reporter.set_task_id("t1")
        result = {"a": 1}
        reporter.emit_completed_threadsafe(result, {"total_seconds": 0.1})
        reporter.emit_error("boom", "x_error")
        assert fake.succeeded == [("t1", result)]
        assert fake.failed == [("t1", {"type": "x_error", "message": "boom"})]

    @pytest.mark.asyncio
    async def test_no_task_id_no_report(self):
        fake = FakeTaskReporter()
        stream = FakeStream()
        reporter = BaseProgressReporter(stream, fake)
        await reporter.report_created({"a": 1})
        reporter.emit(0.2, "stage")
        reporter.emit_heartbeat()
        assert fake.created == []
        assert fake.progress == []
        assert len(stream.frames) == 2

    def test_no_reporter_no_report(self):
        stream = FakeStream()
        reporter = BaseProgressReporter(stream, "task-1")
        reporter.emit(0.2, "stage")
        reporter.emit_completed_threadsafe({"a": 1})
        assert len(stream.frames) == 2
