# 变更记录

本项目遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。
`engine_api_version`（HTTP 契约，当前 `"1"`）与 SDK 版本独立演进。

## [0.5.0] - 2026-11-03

引擎侧模型清单版本：让引擎自带 WebUI 与平台「引擎详情 → 模型管理」看到同一份清单。

### Added

- `aireliable_engine.model_inventory`：把 manifest `models` 块解析为平台同口径结构
  - `build_model_inventory()` → `files[]`（字段对齐 `ModelFileStatus`：`expected_size` /
    `actual_size` / `ready` / `placement_status` / `exclusive_group` / `auto_download` ...）
    与 `variants[]`（对齐 `VariantStatus`：`available` / `model_file_ids` / `missing_file_ids`）
  - `load_manifest_models()` / `resolve_manifest_path()`：自动定位引擎目录 `manifest.yaml`
  - 判定规则与平台逐条一致：json 过滤、1% 大小容差、marker `key_files`、`optional`、
    互斥组 `all_ready`
- `build_engine_app()` 新增 `GET /models`（`?refresh=1` 跳过 5 秒缓存）与
  `GET /sdk/model-inventory.js`（共享前端组件），并新增 `manifest_path` 参数
- `/capabilities` 的 variants 会用清单口径覆盖 `available` / `missing_file_ids` /
  `alias` / `precision` / `vram_required`，保证引擎 WebUI 下拉与平台详情一致
- 共享组件 `src/aireliable_engine/webui/model-inventory.js`：按变体 + 目录展示
  档位可用性、期望大小、实际大小、缺失文件数

### Changed

- SDK 版本号 0.4.0 → 0.5.0；`envs/*/pyproject.toml` 的 wheel 路径同步指向 0.5.0

### Compatibility

- 未接入 `<script src="/sdk/model-inventory.js">` 的引擎 WebUI 行为不变
- 无 manifest / 未声明 `models` 的引擎返回空清单（`manifest_path` / `message` 字段说明原因）

## [0.4.0] - 2026-10-24

通用能力下沉版本：把 13 个引擎各自抄写的设备探测、进度上报、HTTP 骨架收敛到 SDK。
**只新增模块与可选参数，不删除既有公开 API**，未迁移的引擎可原样运行。

### Added

- `aireliable_engine.device`：设备探测唯一实现
  - `probe(mode="auto|platform|local")` / `probe_system()` / `device_info()` / `resolve_device()`
  - `query_free_vram_gb()`（float / `None`）与 `has_vram_for()`（True / False / `None` 三态）
  - `compute_capability()` / `supports_bf16()` / `supports_fp8()`（bf16 需 sm_80+，fp8 需 sm_89+）
  - 平台模式（`AIRELIABLE_CORE_URL`）走 HTTP 且不启用本地缓存；local 模式多源探测并缓存 60s
- `aireliable_engine.progress.BaseProgressReporter`：SSE 帧构造、心跳、完成/错误帧、耗时统计、
  平台任务状态桥接；引擎只保留阶段常量与语义化方法
- `aireliable_engine.server`：引擎 HTTP 骨架与上传 helper
  - `build_engine_app()`：8 标准端点 + CORS + `/log_level` + 静态挂载 + 根路径重定向
    + `extra_routers` / `static_dirs` / `redirect_root` / `startup_hook` / `shutdown_hook`
    / `skip_endpoints` / `infer_request_cls` 扩展点
  - `mount_upload(router, target_dir)`：注册 `POST /upload`（basename 净化、8 位 uuid 前缀、
    1MB 分块、返回 `path` / `filename` / `size`，`url_prefix` 可选返回 `url`）
  - `run_engine_server()` / `parse_server_args()` / `get_engine()` / `get_config()`
- `aireliable_engine.config.EngineConfig`：13 引擎公共配置字段基类（纯 dataclass，
  不含 `__post_init__`；目录创建与设备解析仍留各引擎）
- `aireliable_engine.model_paths`：`resolve_model_paths()` / `check_model_files()`
  - 文件缺失 / 显式 `size_bytes`（1% 容差）/ `format: json|marker` / `optional` 规则
  - 收紧：0 字节文件视为未就绪
- 文档：新增 `docs/device.md`；`docs/http-contract.md` 补进度上报与服务骨架/upload 两节

### Changed

- `supports_bf16()` 改为复用 `compute_capability()`（行为不变：`major >= 8`）
- SDK 版本号 0.3.0 → 0.4.0；引擎 `envs/*/pyproject.toml` 的 wheel 路径同步指向 0.4.0

### Compatibility

- 旧 import 全部保留（`core.gpu_probe` 仍是转发薄壳，签名与返回字段不变）
- 引擎 venv 使用 wheel 安装（非 editable）：升级需重建 wheel 后
  `uv pip install --force-reinstall --no-deps`，或改为 editable 依赖
