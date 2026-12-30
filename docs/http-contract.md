# HTTP 契约（engine_api_version = "1"）

引擎是独立进程。平台用 `python -m <entry> --port <N>` 启动它，然后通过
`http://127.0.0.1:<N>` 调用下列端点。**网络边界只有这条本地回环，不需要公网。**

- 编码：UTF-8 JSON；`Content-Type: application/json`
- 流式：`POST /infer` 返回 `text/event-stream`（SSE）
- 鉴权：本地模式默认无鉴权；远程模式下配置 `auth_token`，除 `/health`、`/capabilities`
  外均需 `Authorization: <auth_token>`（例如 `Bearer xxx`）

## 版本握手

平台启动引擎后先请求 `GET /health`，读取 `engine_api_version`：

- 在平台支持集合内（当前 `"1"`）→ 接管
- 不在集合内 → 拒绝接管并在启动日志中给出明确错误

破坏性变更才提升该版本；新增可选字段不提升。

## 1. GET /health

```json
{"status":"ok","engine_id":"my_engine","state":"idle","uptime":12.3,"engine_api_version":"1"}
```

| 字段 | 说明 |
|---|---|
| `status` | `ok` / `error` |
| `engine_id` | 必须与 manifest 一致 |
| `state` | `idle` / `loading` / `ready` / `inferring` / `error` |
| `uptime` | 进程运行秒数 |
| `engine_api_version` | HTTP 契约版本，默认 `"1"` |

## 2. GET /capabilities

```json
{
  "engine_id": "my_engine",
  "engine_name": "My Engine",
  "capability": "text-to-image",
  "type": "image",
  "variants": [
    {"name":"q4","base_model":"my-base","precision":"q4_k_m","loader":"gguf",
     "vram_required":"8GB","default_steps":20,"default_guidance":7.0,
     "supports_pe":false,"available":true}
  ],
  "loras": [],
  "supported_sizes": ["1024x1024"],
  "default_variant": "q4",
  "capabilities": ["text-to-image"],
  "input_schema": null
}
```

- `capability`：主能力（单数，旧客户端读这个）
- `capabilities`：多能力列表（新客户端优先读）
- `type`：`image` / `voice` / `video` / `threed` / `llm` 等
- `available`：模型文件是否就绪；`false` 时平台会提示缺少模型
- `input_schema`：可选，引擎推理输入的 JSON Schema（供 MCP/表单生成）
- v0.5.0+：`build_engine_app` 会用引擎 `manifest.yaml` 的 `models` 块覆盖
  `available` / `missing_file_ids` / `alias` / `precision` / `vram_required`，
  与平台「引擎详情 → 模型管理」保持同一口径

## 2.1 GET /models（v0.5.0+）

引擎侧模型清单，字段名与平台 `ModelFileChecker` / `VariantStatus` 一致：

```json
{
  "models_root": "models",
  "summary": {"file_count": 24, "ready_files": 21, "variant_count": 6,
              "available_variants": 3, "total_expected_bytes": 66751521896},
  "variants": [
    {"name": "q8", "alias_text": "Q8", "precision": "q8_0",
     "vram_required": "25GB", "available": true,
     "model_file_ids": ["dit-q8", "te-shard1"], "missing_file_ids": []}
  ],
  "files": [
    {"filename": "qwen-image-2.1-Q8_0.gguf", "target_dir": "image/qwen-image-2.1/transformers/",
     "expected_size": 7600000000, "actual_size": 7600000000, "exists": true,
     "size_matched": true, "ready": true, "placement_status": "correct",
     "role": "main", "optional": false, "auto_download": false}
  ]
}
```

- 数据源：引擎目录 `manifest.yaml` 的 `models` 块 + `config.models_root`；
  无 manifest 时返回空清单（含 `message` 说明原因），不返回 404
- `format: json` 文件不参与检测；大小容差 1%；`optional` 缺失不阻断
- `?refresh=1` 跳过 5 秒缓存（文件下载状态变化后强制刷新）
- 共享前端组件：`GET /sdk/model-inventory.js`，WebUI 接入方式见 §引擎服务骨架与 upload

## 3. POST /load

请求：

```json
{"variant": "q4"}
```

响应：

```json
{"variant":"q4","state":"ready","vram_used":"7.2GB","load_time":18.6}
```

- `variant` 可为 `null`：按 `manifest.models.default_variant` 或第一个可用变体决定。
- 幂等：同变体已就绪直接返回（`load_time: 0`）；不同变体先卸载再加载。
- 模型文件缺失返回 `404`；参数非法返回 `400`；其它失败 `500`。

## 4. POST /unload

```json
{"state":"idle","vram_freed":"7.2GB"}
```

无模型加载时幂等返回 `{"state":"idle","vram_freed":"0GB"}`。

## 5. POST /infer（SSE）

请求（网关→引擎内部协议，非 OpenAI 格式）：

```json
{
  "variant": "q4",
  "inputs": {"prompt": "a cat", "steps": 20, "size": "1024x1024"},
  "loras": [{"name":"style","weight":0.8}],
  "lora_explicit": false,
  "images": [{"path":"/abs/in.png","role":"source"}],
  "audios": [{"url":"https://.../ref.wav","role":"speaker"}],
  "videos": [{"path":"/abs/in.mp4","role":"target"}],
  "workflow": "default",
  "task_id": "task-123"
}
```

| 字段 | 说明 |
|---|---|
| `inputs` | 引擎自定义参数；无统一 schema，由引擎文档约定 |
| `images/audios/videos` | 多模态输入，元素支持 `url` / `b64_json` / `path`；`role` 区分用途（`source` / `mask` / `reference` / `control` / `first_frame` / `last_frame` / `speaker` / `target`） |
| `workflow` | 指定工作流名；`null` 用默认 |
| `lora_explicit` | `true` 表示请求方显式指定 LoRA 集合（空数组 = 清空）；`false` 保持已挂载集合 |
| `task_id` | 任务追踪 ID，会写入日志上下文 |

响应为 SSE，每帧 `data: {json}\n\n`：

```text
data: {"progress":0.1,"stage":"loading_model","message":"加载 q4"}
data: {"progress":0.45,"stage":"denoising","step":9,"total":20}
data: {"progress":1.0,"stage":"completed","result":{"images":["/abs/out.png"]},"timing":{"total":6.2}}
```

错误帧（HTTP 仍为 200，错误在流内）：

```text
data: {"progress":0.0,"stage":"error","error":{"type":"engine_busy","message":"引擎正在推理中，请稍后"}}
```

- 引擎忙 / 加载中：`stage=error`，`type=engine_busy` / `model_loading`
- 推理异常：`type=engine_error`
- 客户端断开时引擎应停止后续计算（SDK 默认处理）

### 进度上报（`progress` 模块）

引擎的 `progress_reporter.py` 继承 `BaseProgressReporter`，只保留**阶段常量**与语义化方法
（如 `emit_vae_decoding`），帧构造、心跳、完成/错误帧、耗时统计与平台任务上报由基类负责：

```python
from aireliable_engine import BaseProgressReporter

class ProgressReporter(BaseProgressReporter):
    heartbeat_stage = "generating"      # 可选：覆写心跳默认值

    async def emit_vae_decoding(self, step: int) -> None:
        await self.emit_async(0.8, "vae_decoding", step=step)
```

- 构造兼容两种旧形态：`ProgressReporter(stream, task_id="")`（TTS 类）与
  `ProgressReporter(stream, task_reporter=reporter)`（视频类）
- 设置 `task_id` / `task_reporter` 后，`init_task_reporter()` 会按
  `created → running → succeeded/failed` 桥接平台任务状态

## 6. GET /status

```json
{
  "state":"ready",
  "loaded_variant":"q4",
  "vram_used":"7.2GB",
  "vram_total":"24GB",
  "loaded_loras":["style"],
  "last_used_at":1740000000.0,
  "uptime":300.5,
  "extra":{}
}
```

`extra` 用于引擎私有状态（平台原样透传）。

## 7. POST /lora/load

```json
{"name":"style","weight":0.8}
```

响应：

```json
{"name":"style","weight":0.8,"loaded_loras":["style"]}
```

## 8. POST /lora/unload

```json
{"name":"style"}
```

响应：

```json
{"name":"style","loaded_loras":[]}
```

## 错误格式

非 SSE 端点的错误遵循 FastAPI 默认：

```json
{"detail":"模型文件不存在: ..."}
```

引擎内部统一错误对象（`ErrorResponse`）用于需要结构化错误的场景：

```json
{"error":{"type":"engine_error","message":"...","code":500}}
```

## 可选管理端点

`create_engine_app` 还会挂载以下只读/管理接口，平台 WebUI 使用：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/workflows` | 列出工作流 |
| GET/PUT/DELETE | `/workflows/{name}` | 读取 / 保存 / 删除工作流 |
| POST | `/workflows/{name}/reload` | 清缓存重载 |
| GET | `/workflows/{name}/validate` | 校验工作流合法性 |
| GET | `/nodes` | 列出已注册节点 |
| GET | `/nodes/definitions` | 节点定义（端口/参数 schema） |
| GET | `/nodes/{node_type}` | 单个节点定义 |
| GET/POST | `/log_level` | 查询 / 动态设置日志级别 |

## 引擎服务骨架与 upload

8 端点、CORS、`/log_level`、根路径 307、静态挂载由 `build_engine_app` 注册，
引擎只声明差异（额外路由、静态目录、启停钩子）：

```python
router = APIRouter()
mount_upload(router, lambda: get_config().output_root / "uploads")  # 请求时解析目录
app = build_engine_app(MyEngine, config=config,
                       static_dirs={"/ui": WEBUI, "/output": config.output_root},
                       extra_routers=[router])
run_engine_server(app, config=config)
```

- `mount_upload` 注册 `POST /upload`（字段名 `file`）：文件名只取 basename（防路径穿越）
  + 8 位 uuid 前缀（防重名），1MB 分块写盘，返回 `{"path","filename","size"}`；
  `url_prefix` 非空时追加 `url`（如 VSR 的 `/output/uploads`）。
- `target_dir` 可传固定路径或零参函数（引擎 import 早于配置解析）。
- 路由顺序：标准端点 → 根路径重定向 → `/log_level` → 静态目录 → `extra_routers`
  （额外路由最后注册，便于 catch-all 反向代理）。
- 模型清单 WebUI（v0.5.0+）：在 `index.html` 的 `</body>` 前加

  ```html
  <div id="sdk-model-inventory"></div>
  <script src="/sdk/model-inventory.js?v=0.5.0"></script>
  ```

  组件自动 `fetch('/models')` 并渲染档位 / 文件 / 期望大小；窄布局可加
  `data-open="false"` 让文件表默认折叠。

## 最小联调脚本

```bash
curl http://127.0.0.1:7100/health
curl http://127.0.0.1:7100/capabilities
curl http://127.0.0.1:7100/models
curl -X POST http://127.0.0.1:7100/load -H "Content-Type: application/json" -d '{"variant":"default"}'
curl -N -X POST http://127.0.0.1:7100/infer -H "Content-Type: application/json" \
  -d '{"variant":"default","inputs":{"value":"hello"}}'
```
