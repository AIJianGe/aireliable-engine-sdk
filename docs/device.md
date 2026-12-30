# 设备探测

引擎不需要自己摸硬件。`aireliable_engine.device` 提供唯一实现：GPU 是否存在、设备名、
驱动版本、显存总量/可用量。平台 core 也用同一份代码（经 `core.gpu_probe` 转发薄壳），
因此引擎日志与平台 UI 的口径永远一致。

## 两种工作模式

| 模式 | 触发条件 | 数据来源 | 缓存 |
|---|---|---|---|
| `platform` | 环境变量 `AIRELIABLE_CORE_URL` 存在 | HTTP 查平台 core（权威源） | 不缓存（core 自己已有 60s 缓存） |
| `local` | 无 core（开发者单独 `uv run` 引擎） | 本机多源探测 | 系统层 60s TTL |

`mode="auto"`（默认）按上表自动选择。`platform` 请求失败会自动回退 `local`，
并在 `probe_errors[0]` 留下 `{"stage": "platform", ...}`。

`platform` 模式下：

- 有 `AIRELIABLE_ENGINE_ID` → `GET /engines/{id}/torch_status`（读 `gpu_probe` 段）
- 无 → `GET /system/info`

`local` 模式的兜底链（任一成立即认为 GPU 存在）：

1. `nvidia-smi`（PATH → `System32` → `NVSMI` → 注册表）
2. 进程内 `torch.cuda`（引擎进程通常已装 torch，最省一次子进程）
3. 引擎 venv 的 `python -c` + torch（当前进程 import 不到 torch 时）
4. `nvcuda.dll` / `libcuda.so.1` 存在性（工具缺失时的弱证据）

## 常用 API

```python
from aireliable_engine.device import (
    compute_capability, device_info, has_vram_for, query_free_vram_gb,
    resolve_device, supports_bf16, supports_fp8,
)

dev = resolve_device()                  # "cuda" / "cuda:1" / "cpu"
info = device_info()                    # DeviceInfo（device / name / total_vram_gb / free_vram_gb / ...）

free_gb = query_free_vram_gb()          # float GB，查不到返回 None
enough = has_vram_for(10.0)             # True / False / None（None 表示未知，请自行决定放行或降级）
cc = compute_capability()               # (major, minor)，如 (8, 6)；查不到返回 None
bf16 = supports_bf16()                  # compute capability >= 8.0（Ampere 及更新）
fp8 = supports_fp8()                    # sm_89（Ada）或 sm_90+（Hopper）
```

三态设计是刻意的：**查不到不等于不够**。调用方拿到 `None` 时应降级或跳过检查，
不要把「未知」当成「不满足」。

## dtype 能力

SDK 只回答「这个设备支持什么 dtype」，**具体用哪个 dtype 由引擎的量化方案决定**：

| 函数 | 判定 | 说明 |
|---|---|---|
| `compute_capability()` | `torch.cuda.get_device_capability()` | `cpu` / 无 CUDA / torch 缺失 / 查询异常 → `None` |
| `supports_bf16()` | `major >= 8` | Ampere（sm_80+）起支持 bfloat16 |
| `supports_fp8()` | `major >= 9` 或 `major == 8 and minor >= 9` | FP8 Tensor Core 自 Ada（sm_89）起；Turing（sm_75）不支持 |

- 只依赖进程内 torch（`nvidia-smi` 不提供 capability，不为此再起子进程）；查不到返回
  `False` / `None`，调用方按保守档位处理。
- `device="cuda:1"` 会按卡号查询对应设备；显式传 `"cpu"` 直接返回 `None` / `False`。
- 逐层（VAE / text encoder / DiT）dtype 组合、fp8 权重缩放等策略仍留在引擎，
  平台与 SDK 不做统一裁决。

需要原始字段（`source` / `probe_errors` / `probed_at` 等）时用：

```python
from aireliable_engine.device import probe

raw = probe(mode="auto", timeout=10.0, force=False)
# {"gpu_present": bool, "source": "nvidia_smi|torch|nvcuda_dll|none|platform", ...}
```

## 设备策略：`AIRELIABLE_DEVICE_POLICY`

平台启动引擎子进程时会注入该环境变量，取值 `auto` / `gpu` / `gpu+cpu` / `cpu`。
优先级由平台决定（显存预检降级 override > runtime.json > local_config），
SDK 只负责读取，不要在引擎里另做一套。

```python
resolve_device()          # 读环境变量；未注入按 auto 处理
resolve_device("cpu")     # 显式覆盖
resolve_device(cuda_index=1)  # "cuda:1"
```

> `resolve_device(cuda_index=None)` 返回 `"cuda"` 而非 `"cuda:0"`——这是为了保持
> 多数存量引擎的旧行为。需要显式卡号时传 `cuda_index`。

> `auto` 以进程内 `torch.cuda.is_available()` 为唯一事实源；torch 未安装或为
> CPU-only 构建时返回 `"cpu"`（即使 nvidia-smi 能看到卡）——推理由 torch 执行，
> 把 cuda 交给无 CUDA 能力的 torch 只会让加载失败。判断「机器有没有 GPU」请用
> `probe()` / `device_info()`，两套口径不要混用。

## 迁移已有代码时

- **保留原数据源**：把原来的 `torch.cuda.mem_get_info()` 迁移成
  `query_free_vram_gb(source="torch")`，不要顺手换成 `nvidia-smi` 口径。
- **决策不迁移**：要不要卸载别的引擎、能否接受降级，仍由平台 core / 引擎自己决定；
  SDK 只回答「现在有多少」。
- **异常语义不变**：原来 `mem_get_info` 失败抛异常的逻辑不要被 `None` 悄悄吞掉，
  需要显式判断并保留原有降级分支。

## 缓存与刷新

- `local` 系统层结果缓存 60 秒（一次环境 Tab 打开不会反复起子进程）
- `force=True` 强制刷新，用于「重新检测」按钮与安装流程
- `clear_cache()` 清空缓存（测试用）

## 平台侧说明

`core/src/core/gpu_probe.py` 仅保留 `probe` / `detect_system_cuda` / `clear_cache`
三个转发函数，签名与返回字段与 0.3.0 之前完全一致；`detect_system_cuda` 只探系统层
（对应 `device.probe_system()`），不叠加 torch。
