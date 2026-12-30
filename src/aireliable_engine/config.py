"""引擎公共运行配置基类（任务 71 P1-B）。

13 个引擎的 ``EngineConfig`` 原本各自重复声明同一批公共字段：
``engine_id`` / ``engine_name`` / ``capability`` / ``engine_type`` / ``port`` /
``host`` / ``models_root`` / ``data_root`` / ``project_root`` / ``output_root`` /
``device`` / ``log_level`` / ``core_url`` / ``device_policy``。

本模块把它们收敛为基类，引擎侧只保留两类内容：

    1. **自有默认值**（如 ``port = DEFAULT_PORT``、ernie 的 ``device = "cuda"``）
    2. **引擎扩展字段**（模型子目录 / 子进程端口区间 / 生成参数 ...）

用法::

    from dataclasses import dataclass, field
    from pathlib import Path

    from aireliable_engine import EngineConfig as BaseEngineConfig

    @dataclass
    class EngineConfig(BaseEngineConfig):
        # 自有默认值（覆盖基类占位默认）
        engine_id: str = ENGINE_ID
        port: int = DEFAULT_PORT

        # 引擎扩展字段
        model_dir: Path = field(init=False)

        def __post_init__(self) -> None:
            self.model_dir = self.models_root / MODEL_SUBDIR
            self.output_root.mkdir(parents=True, exist_ok=True)

注意：
    - 基类**不做**任何 ``__post_init__`` 副作用（目录创建 / 设备解析 / 环境变量
      读取仍留在各引擎），避免改变既有引擎的启动行为；
    - 基类默认值只是占位（``engine_id=""`` / ``port=8001``），引擎应显式覆盖，
      不要在无参构造场景下依赖基类默认值。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class EngineConfig:
    """引擎公共配置字段（13 引擎共享的超集）。

    Attributes:
        engine_id: 引擎 ID（与 manifest.yaml 一致）
        engine_name: 引擎显示名
        capability: 能力标识（text-to-image / tts / chat ...）
        engine_type: 引擎类型（image / voice / video / llm ...）
        port: HTTP 服务端口
        host: 监听地址
        models_root: 模型根目录（``AIRELIABLE_MODELS_ROOT``）
        data_root: 数据根目录
        project_root: 项目根目录
        output_root: 产物输出目录
        device: 推理设备（auto / cpu / cuda / cuda:N）
        log_level: 日志级别
        core_url: 平台 core API 地址（``AIRELIABLE_CORE_URL``）
        device_policy: 设备策略（auto / gpu / gpu+cpu / cpu）
    """

    # ===== 身份 =====
    engine_id: str = ""
    engine_name: str = ""
    capability: str = ""
    engine_type: str = ""

    # ===== 服务 =====
    port: int = 8001
    host: str = "127.0.0.1"
    log_level: str = "INFO"

    # ===== 路径 =====
    models_root: Path = Path("models")
    data_root: Path = Path("data")
    project_root: Path = Path(".")
    output_root: Path = Path("output")

    # ===== 设备 / 平台 =====
    device: str = "auto"
    device_policy: str = "auto"
    core_url: str | None = None
