"""设备探测（任务 71：从 ``core.gpu_probe`` 下沉到 SDK）。

背景
----
同一份「这台机器有没有可用 GPU / 还剩多少显存」的事实，过去平台有一份实现
（``core.gpu_probe``），13 个引擎里又各自摸了一遍硬件。本模块把它收敛成唯一实现：

    - 引擎子进程：``from aireliable_engine.device import resolve_device, query_free_vram_gb``
    - 平台 core：``from aireliable_engine.device import probe``（core 侧保留转发薄壳）

两种工作模式
------------
``platform``
    环境变量 ``AIRELIABLE_CORE_URL`` 存在时默认启用。直接查平台 core：
    - 有 ``AIRELIABLE_ENGINE_ID`` → ``GET /engines/{id}/torch_status``（含 ``gpu_probe``）
    - 否则 → ``GET /system/info``
    平台是权威源，与 UI / 显存预检口径一致；此模式**不使用本地缓存**（core 已有缓存）。

``local``
    无 core（开发者单独 ``uv run`` 引擎）时使用。多源探测：
    1. ``nvidia-smi``（PATH → System32 → NVSMI → 注册表）—— 设备名 / 驱动版本 / CUDA 版本
    2. 进程内 ``torch.cuda``                           —— 引擎已装 torch 时最省一次子进程
    3. 引擎 venv 的 python + torch                     —— 仅当当前进程 import 不到 torch
    4. ``nvcuda.dll`` / ``libcuda.so.1`` 存在性        —— 驱动已装的弱证据
    结果缓存 60 秒，``force=True`` 可刷新。

设计约束
--------
    - 只做「查询」，不做「决策」：显存是否够、要不要卸载别的引擎由 core 决定
    - 探测失败必须留 ``probe_errors``，不允许静默返回「无 GPU」
    - 迁移时用 ``source`` 显式保留原数据源，避免顺手统一改变引擎行为
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# 本地探测结果缓存 TTL（秒）
_CACHE_TTL_SECONDS = 60.0

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"at": 0.0, "value": None}

# Windows 下隐藏子进程控制台窗口
_CREATE_NO_WINDOW = (
    getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
)

# nvidia-smi 机器可读查询字段（一次调用同时拿到设备名 / 驱动版本 / 显存）
_QUERY_FIELDS = "name,driver_version,memory.total,memory.free"

# 用引擎 venv 的 Python 补齐设备名与显存（仅在当前进程 import 不到 torch 时启用）
_TORCH_PROBE_SCRIPT = (
    "import json\n"
    "import torch\n"
    "info = {'device_name': '', 'vram_total_mb': None, 'cuda_version': ''}\n"
    "if torch.cuda.is_available():\n"
    "    info['device_name'] = torch.cuda.get_device_name(0)\n"
    "    info['vram_total_mb'] = int("
    "torch.cuda.get_device_properties(0).total_memory / 1024 / 1024)\n"
    "    info['cuda_version'] = torch.version.cuda or ''\n"
    "print(json.dumps(info))\n"
)


# ===== 环境变量 =====


def core_url() -> str:
    """平台 core 地址（未注入时为空字符串）。"""
    return os.environ.get("AIRELIABLE_CORE_URL", "").strip()


def engine_id() -> str:
    """当前引擎 ID（未注入时为空字符串）。"""
    return os.environ.get("AIRELIABLE_ENGINE_ID", "").strip()


def device_policy_from_env() -> str:
    """平台注入的设备策略（``auto`` / ``gpu`` / ``gpu+cpu`` / ``cpu``）。

    来源优先级由 core 决定：显存预检降级 override > runtime.json > local_config。
    未注入时返回空字符串。
    """
    return os.environ.get("AIRELIABLE_DEVICE_POLICY", "").strip().lower()


# ===== 内部工具（local 模式） =====


def _system_root() -> Path:
    return Path(
        os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
    )


def _nvidia_smi_candidates() -> list[str]:
    """按优先级返回 nvidia-smi 候选可执行文件。

    第 1 项是命令名（走 PATH），后续是常见安装位置与注册表记录，
    用于覆盖「PATH 未包含 nvidia-smi 所在目录」的场景。
    """
    candidates: list[str] = ["nvidia-smi"]
    if sys.platform != "win32":
        return candidates

    candidates.append(str(_system_root() / "System32" / "nvidia-smi.exe"))

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates.append(
        str(Path(program_files) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe")
    )

    # 注册表：驱动安装时记录的 NVSMI 目录（键不存在属正常情况）
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\NVIDIA Corporation\Global\NVSMI",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "NVSMI_PATH")
            if value:
                candidates.append(str(Path(value) / "nvidia-smi.exe"))
    except Exception:
        pass

    return candidates


def _run_nvidia_smi(
    args: list[str], timeout: float
) -> tuple[Optional[str], Optional[dict]]:
    """依次尝试候选路径执行 nvidia-smi。

    Returns:
        (stdout, last_error)：成功时 last_error 为 None；
        全部失败时 stdout 为 None，last_error 记录最后一次失败原因。
    """
    last_error: Optional[dict] = None
    for exe in _nvidia_smi_candidates():
        try:
            proc = subprocess.run(
                [exe, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=_CREATE_NO_WINDOW,
            )
        except FileNotFoundError:
            last_error = {
                "stage": "nvidia_smi",
                "exe": exe,
                "error": "FileNotFoundError（命令不存在）",
            }
            continue
        except subprocess.TimeoutExpired:
            last_error = {
                "stage": "nvidia_smi",
                "exe": exe,
                "error": f"TimeoutExpired（>{timeout:.1f}s）",
            }
            continue
        except Exception as e:  # 权限 / 解码 / OS 错误
            last_error = {
                "stage": "nvidia_smi",
                "exe": exe,
                "error": f"{type(e).__name__}: {e}",
            }
            continue

        if proc.returncode != 0:
            last_error = {
                "stage": "nvidia_smi",
                "exe": exe,
                "error": f"exit={proc.returncode} {proc.stderr.strip()[:200]}",
            }
            continue
        return proc.stdout, None

    return None, last_error


def _parse_query_csv(stdout: str) -> dict:
    """解析 ``--query-gpu=name,driver_version,memory.total,memory.free`` 的 CSV 输出。"""
    lines = [line for line in stdout.strip().splitlines() if line.strip()]
    if not lines:
        return {}
    parts = [p.strip() for p in lines[0].split(",")]
    vram = None
    vram_free = None
    if len(parts) > 2 and parts[2].isdigit():
        vram = int(parts[2])
    if len(parts) > 3 and parts[3].isdigit():
        vram_free = int(parts[3])
    return {
        "device_name": parts[0] if len(parts) > 0 else "",
        "driver_version": parts[1] if len(parts) > 1 else "",
        "vram_total_mb": vram,
        "vram_free_mb": vram_free,
    }


def _parse_full_output(stdout: str) -> dict:
    """从 nvidia-smi 全量输出中提取 Driver Version 与 CUDA Version。"""
    driver = ""
    cuda = ""
    match = re.search(r"Driver Version:\s*([\d.]+)", stdout)
    if match:
        driver = match.group(1)
    match = re.search(r"CUDA Version:\s*([\d.]+)", stdout)
    if match:
        cuda = match.group(1)
    return {"driver_version": driver, "cuda_driver_version": cuda}


def _has_nvcuda_dll() -> bool:
    """判断 NVIDIA 驱动库是否存在（驱动已安装的直接证据）。"""
    if sys.platform != "win32":
        return any(
            Path(p).exists()
            for p in (
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib64/libcuda.so.1",
            )
        )
    return (_system_root() / "System32" / "nvcuda.dll").exists()


def _venv_python(env_path: Path) -> Optional[Path]:
    """返回引擎 venv 的解释器路径（不存在返回 None）。"""
    venv = env_path / ".venv"
    candidates = (
        [venv / "Scripts" / "python.exe"]
        if sys.platform == "win32"
        else [venv / "bin" / "python"]
    )
    for path in candidates:
        if path.exists():
            return path
    return None


def _probe_inprocess_torch() -> Optional[dict]:
    """用当前进程的 torch 探测（引擎子进程内最省事；core 进程无 torch 时返回 None）。"""
    try:
        import torch  # noqa: PLC0415 - 延迟导入，避免 SDK 强依赖 torch
    except Exception:
        return None

    try:
        if not torch.cuda.is_available():
            return {"available": False}
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "available": True,
            "device_name": torch.cuda.get_device_name(0),
            "vram_total_mb": int(total_bytes / 1024 / 1024),
            "vram_free_mb": int(free_bytes / 1024 / 1024),
            "torch_cuda_version": getattr(torch.version, "cuda", "") or "",
        }
    except Exception as e:
        return {
            "available": False,
            "error": {"stage": "torch_inprocess", "error": f"{type(e).__name__}: {e}"},
        }


def _probe_via_torch_python(env_path: Path, timeout: float) -> dict:
    """用引擎 venv 的 torch 补齐设备名与显存（当前进程 import 不到 torch 时的兜底）。"""
    python = _venv_python(env_path)
    if python is None:
        return {
            "error": {
                "stage": "torch_python",
                "error": f"venv python 不存在: {env_path / '.venv'}",
            }
        }

    try:
        proc = subprocess.run(
            [str(python), "-c", _TORCH_PROBE_SCRIPT],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return {
            "error": {
                "stage": "torch_python",
                "error": f"TimeoutExpired（>{timeout:.1f}s）",
            }
        }
    except Exception as e:
        return {
            "error": {"stage": "torch_python", "error": f"{type(e).__name__}: {e}"}
        }

    if proc.returncode != 0:
        return {
            "error": {
                "stage": "torch_python",
                "error": f"exit={proc.returncode} {proc.stderr.strip()[:200]}",
            }
        }

    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    if not lines:
        return {"error": {"stage": "torch_python", "error": "输出为空"}}
    try:
        data = json.loads(lines[-1])
    except Exception as e:
        return {
            "error": {"stage": "torch_python", "error": f"输出解析失败: {e}"}
        }

    return {
        "device_name": data.get("device_name") or "",
        "vram_total_mb": data.get("vram_total_mb"),
        "torch_cuda_version": data.get("cuda_version") or "",
    }


def _probe_system_layer(timeout: float = 10.0, *, force: bool = False) -> dict:
    """系统层探测（nvidia-smi 两路 + nvcuda.dll），结果缓存 60 秒。

    只涉及操作系统可见信息，不含 torch —— core 的 ``detect_system_cuda``
    与引擎侧 ``probe`` 共用同一份缓存。
    """
    if not force:
        with _CACHE_LOCK:
            cached = _CACHE["value"]
            if cached and (time.monotonic() - _CACHE["at"]) < _CACHE_TTL_SECONDS:
                return dict(cached)

    errors: list[dict] = []
    device_name = ""
    driver_version = ""
    cuda_version = ""
    vram_mb: Optional[int] = None
    vram_free_mb: Optional[int] = None
    smi_ok = False

    # 整体时间预算：两次调用各占一半，避免最坏情况叠加到 2 倍超时
    deadline = time.monotonic() + timeout * 2

    def _remaining() -> float:
        return max(0.5, deadline - time.monotonic())

    # ① 机器可读查询：设备名 + 驱动版本 + 显存
    stdout, error = _run_nvidia_smi(
        [f"--query-gpu={_QUERY_FIELDS}", "--format=csv,noheader,nounits"],
        _remaining(),
    )
    if error:
        errors.append(error)
    if stdout:
        parsed = _parse_query_csv(stdout)
        if parsed:
            device_name = parsed.get("device_name", "") or ""
            driver_version = parsed.get("driver_version", "") or ""
            vram_mb = parsed.get("vram_total_mb")
            vram_free_mb = parsed.get("vram_free_mb")
            smi_ok = True

    # ② 全量输出：CUDA Version（nvidia-smi 没有对应的 query 字段）
    stdout, error = _run_nvidia_smi([], _remaining())
    if error:
        errors.append(error)
    elif stdout:
        parsed = _parse_full_output(stdout)
        cuda_version = parsed["cuda_driver_version"]
        if not driver_version:
            driver_version = parsed["driver_version"]
        smi_ok = True

    result = {
        "smi_ok": smi_ok,
        "device_name": device_name,
        "driver_version": driver_version,
        "cuda_driver_version": cuda_version,
        "vram_total_mb": vram_mb,
        "vram_free_mb": vram_free_mb,
        "nvcuda_dll": _has_nvcuda_dll(),
        "errors": errors,
    }

    if smi_ok:
        logger.info(
            "GPU 探测成功（nvidia-smi）: device=%s driver=%s cuda=%s vram=%sMB",
            device_name or "?", driver_version or "?", cuda_version or "?", vram_mb,
        )
    else:
        logger.warning(
            "nvidia-smi 探测失败，尝试兜底。errors=%s nvcuda_dll=%s",
            errors[-1] if errors else None, result["nvcuda_dll"],
        )

    with _CACHE_LOCK:
        _CACHE["at"] = time.monotonic()
        _CACHE["value"] = dict(result)
    return result


def probe_system(timeout: float = 10.0, *, force: bool = False) -> dict:
    """只探测系统层（nvidia-smi + nvcuda.dll），不叠加 torch。

    供 core 的 ``detect_system_cuda`` 使用：语义与旧 ``gpu_probe._probe_system`` 一致。

    Returns:
        dict: ``smi_ok`` / ``device_name`` / ``driver_version`` /
        ``cuda_driver_version`` / ``vram_total_mb`` / ``vram_free_mb`` /
        ``nvcuda_dll`` / ``errors``。
    """
    return _probe_system_layer(timeout, force=force)


def _probe_local(
    timeout: float = 10.0,
    *,
    force: bool = False,
    env_path: Optional[Path] = None,
    torch_available: Optional[bool] = None,
) -> dict:
    """本地多源探测：系统层（带缓存）+ torch 兜底。"""
    system = _probe_system_layer(timeout, force=force)
    errors = list(system["errors"])
    device_name = system["device_name"]
    vram_mb = system["vram_total_mb"]
    vram_free_mb = system["vram_free_mb"]
    torch_cuda_version = ""
    torch_ok = False

    # torch 兜底只在 nvidia-smi 失败时启用
    if not system["smi_ok"]:
        if torch_available is None:
            # 调用方未指定 → 先试当前进程（引擎内通常已装 torch）
            inprocess = _probe_inprocess_torch()
            if inprocess is not None:
                if inprocess.get("error"):
                    errors.append(inprocess["error"])
                torch_ok = bool(inprocess.get("available"))
                if torch_ok:
                    device_name = device_name or inprocess.get("device_name", "")
                    if vram_mb is None:
                        vram_mb = inprocess.get("vram_total_mb")
                    if vram_free_mb is None:
                        vram_free_mb = inprocess.get("vram_free_mb")
                    torch_cuda_version = inprocess.get("torch_cuda_version", "") or ""
            elif env_path is not None:
                # 当前进程 import 不到 torch → 用引擎 venv 的 python
                extra = _probe_via_torch_python(env_path, timeout)
                if extra.get("error"):
                    errors.append(extra["error"])
                else:
                    torch_ok = bool(
                        extra.get("device_name") or extra.get("vram_total_mb")
                    )
                    device_name = device_name or extra.get("device_name", "")
                    if vram_mb is None:
                        vram_mb = extra.get("vram_total_mb")
                    torch_cuda_version = extra.get("torch_cuda_version", "") or ""
        elif torch_available and env_path is not None:
            # 调用方已确认 torch 侧 GPU 可用 → 只补齐设备名 / 显存
            extra = _probe_via_torch_python(env_path, timeout)
            if extra.get("error"):
                errors.append(extra["error"])
            else:
                device_name = device_name or extra.get("device_name", "")
                if vram_mb is None:
                    vram_mb = extra.get("vram_total_mb")
                torch_cuda_version = extra.get("torch_cuda_version", "") or ""

    if torch_available is not None:
        torch_ok = bool(torch_available) or torch_ok

    if system["smi_ok"]:
        source = "nvidia_smi"
    elif torch_ok:
        source = "torch"
    elif system["nvcuda_dll"]:
        source = "nvcuda_dll"
    else:
        source = "none"

    result = {
        "gpu_present": source != "none",
        "source": source,
        "device_name": device_name or "",
        "driver_version": system["driver_version"] or "",
        "cuda_driver_version": system["cuda_driver_version"] or "",
        "torch_cuda_version": torch_cuda_version,
        "vram_total_mb": vram_mb,
        "vram_free_mb": vram_free_mb,
        "nvidia_smi_available": bool(system["smi_ok"]),
        "probe_errors": errors,
        "probed_at": time.time(),
    }

    if not result["gpu_present"]:
        logger.warning("GPU 探测全部失败，判定为无 GPU。errors=%s", errors)

    return result


# ===== 平台模式 =====


def _platform_probe(timeout: float = 5.0) -> dict:
    """通过 core HTTP 查询设备信息（权威源，不使用本地缓存）。"""
    url = core_url()
    if not url:
        raise RuntimeError("AIRELIABLE_CORE_URL 未设置，无法使用 platform 模式")

    import httpx  # noqa: PLC0415 - SDK 已依赖 httpx

    base = url.rstrip("/")
    try:
        if engine_id():
            endpoint = f"{base}/engines/{engine_id()}/torch_status"
            resp = httpx.get(endpoint, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            gpu = payload.get("gpu_probe") or {}
            result = {
                "gpu_present": bool(gpu.get("gpu_present")),
                "source": "platform",
                "device_name": gpu.get("device_name", "") or "",
                "driver_version": gpu.get("driver_version", "") or "",
                "cuda_driver_version": (
                    gpu.get("cuda_driver_version")
                    or payload.get("system_cuda")
                    or ""
                ),
                "torch_cuda_version": gpu.get("torch_cuda_version", "") or "",
                "vram_total_mb": gpu.get("vram_total_mb"),
                "vram_free_mb": gpu.get("vram_free_mb"),
                "nvidia_smi_available": bool(gpu.get("nvidia_smi_available")),
                "probe_errors": gpu.get("probe_errors") or [],
                "probe_source": gpu.get("source", ""),
                "probed_at": time.time(),
            }
        else:
            endpoint = f"{base}/system/info"
            resp = httpx.get(endpoint, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            result = {
                "gpu_present": bool(payload.get("gpu_detected")),
                "source": "platform",
                "device_name": payload.get("gpu_name", "") or "",
                "driver_version": payload.get("driver_version", "") or "",
                "cuda_driver_version": payload.get("cuda_version", "") or "",
                "torch_cuda_version": "",
                "vram_total_mb": (
                    int(payload["gpu_vram_gb"] * 1024)
                    if payload.get("gpu_vram_gb")
                    else None
                ),
                "vram_free_mb": (
                    int(payload["gpu_free_vram_gb"] * 1024)
                    if payload.get("gpu_free_vram_gb")
                    else None
                ),
                "nvidia_smi_available": bool(payload.get("gpu_detected")),
                "probe_errors": [],
                "probe_source": "core.system_info",
                "probed_at": time.time(),
            }
        return result
    except Exception as e:
        raise RuntimeError(f"platform 探测失败: {type(e).__name__}: {e}") from e


# ===== 对外接口 =====


def probe(
    mode: str = "auto",
    *,
    timeout: float = 10.0,
    force: bool = False,
    env_path: Optional[Path] = None,
    torch_available: Optional[bool] = None,
) -> dict:
    """探测 GPU 与 CUDA 驱动状态。

    Args:
        mode: ``auto``（有 core 走 platform，否则 local）/ ``platform`` / ``local``。
        timeout: 单次子进程超时秒数；local 系统层整体预算为 ``timeout * 2``。
        force: local 模式下忽略 60 秒缓存。
        env_path: 引擎环境目录，仅在当前进程 import 不到 torch 时用于兜底。
        torch_available: 直接指定 torch 侧 GPU 是否可用（调用方已知时避免重复探测）。

    Returns:
        dict: ``gpu_present`` / ``source`` / ``device_name`` / ``driver_version`` /
        ``cuda_driver_version`` / ``torch_cuda_version`` / ``vram_total_mb`` /
        ``vram_free_mb`` / ``nvidia_smi_available`` / ``probe_errors`` / ``probed_at``。
    """
    normalized = (mode or "auto").strip().lower()
    if normalized not in {"auto", "platform", "local"}:
        raise ValueError(f"不支持的 mode: {mode!r}（可选 auto / platform / local）")

    if normalized == "auto":
        normalized = "platform" if core_url() else "local"

    if normalized == "platform":
        try:
            return _platform_probe(timeout=min(timeout, 5.0))
        except Exception as e:
            logger.warning("platform 模式探测失败，回退 local：%s", e)
            result = _probe_local(
                timeout, force=force, env_path=env_path,
                torch_available=torch_available,
            )
            result["probe_errors"] = [
                {"stage": "platform", "error": str(e)},
                *result.get("probe_errors", []),
            ]
            return result

    return _probe_local(
        timeout, force=force, env_path=env_path, torch_available=torch_available
    )


@dataclass(frozen=True)
class DeviceInfo:
    """设备信息快照（引擎侧展示 / 决策输入）。"""

    device: str = "cpu"
    name: str = ""
    total_vram_gb: float = 0.0
    free_vram_gb: float = 0.0
    driver_version: str = ""
    cuda_version: str = ""
    source: str = "none"
    probe_errors: list[dict] = field(default_factory=list)


def device_info(
    mode: str = "auto", *, cuda_index: Optional[int] = None, timeout: float = 10.0
) -> DeviceInfo:
    """返回设备信息快照（device 字段已按设备策略解析）。"""
    raw = probe(mode, timeout=timeout)
    return DeviceInfo(
        device=resolve_device(cuda_index=cuda_index),
        name=raw.get("device_name", "") or "",
        total_vram_gb=round((raw.get("vram_total_mb") or 0) / 1024.0, 2),
        free_vram_gb=round((raw.get("vram_free_mb") or 0) / 1024.0, 2),
        driver_version=raw.get("driver_version", "") or "",
        cuda_version=raw.get("cuda_driver_version", "") or "",
        source=raw.get("source", "none"),
        probe_errors=list(raw.get("probe_errors") or []),
    )


def get_device_name(device: str = "auto") -> str:
    """返回设备显示名称（日志 / UI 展示用）。

    - ``cpu`` → ``"CPU"``
    - ``cuda`` / ``cuda:N`` → 进程内 torch 能给出卡名时用卡名；
      否则回落多源探测到的设备名；都拿不到时返回设备字符串本身。
    """
    target = resolve_device(device)
    if target == "cpu":
        return "CPU"

    index = int(target.split(":", 1)[1]) if ":" in target else 0
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(index)
            if name:
                return name
    except Exception:
        pass

    name = _probe_system_layer().get("device_name") or ""
    return name or target


def resolve_device(
    policy: Optional[str] = None, *, cuda_index: Optional[int] = None
) -> str:
    """按设备策略解析出设备字符串。

    策略优先级：参数 ``policy`` → ``AIRELIABLE_DEVICE_POLICY`` → ``auto``。

    Args:
        policy: ``auto`` / ``gpu`` / ``cuda`` / ``cuda:N`` / ``cpu`` / ``gpu+cpu``。
        cuda_index: 指定卡号时返回 ``cuda:N``；None 返回 ``cuda``（保持多数引擎旧行为）。

    Returns:
        ``"cpu"`` 或 ``"cuda"`` / ``"cuda:N"``。
    """
    normalized = (policy or device_policy_from_env() or "auto").strip().lower()

    def _cuda() -> str:
        return f"cuda:{cuda_index}" if cuda_index is not None else "cuda"

    if normalized == "cpu":
        return "cpu"
    if normalized.startswith("cuda:"):
        return normalized
    if normalized in {"cuda", "gpu", "gpu+cpu"}:
        # gpu+cpu 的混合编排由引擎自己实现，这里只给出 GPU 侧设备
        return _cuda()
    if normalized != "auto":
        logger.warning("未知设备策略 %r，按 auto 处理", normalized)

    # auto：以进程内 torch 为唯一事实源（推理最终由 torch 执行）。
    # 不做多源兜底推断——有 NVIDIA 卡但 torch 是 CPU-only 构建 / 未安装时，
    # 交给 cuda 设备只会让模型加载失败，此时必须回退 cpu（保持各引擎旧语义）。
    try:
        import torch  # noqa: PLC0415 - 延迟导入，避免 SDK 强依赖 torch

        if torch.cuda.is_available():
            return _cuda()
    except Exception:
        pass
    return "cpu"


def query_free_vram_gb(
    *, source: str = "auto", timeout: float = 10.0
) -> Optional[float]:
    """查询当前可用显存（GB）；查不到返回 None（调用方决定是否跳过检查）。

    Args:
        source: ``auto``（默认）/ ``torch``（进程内 ``mem_get_info``）/ ``probe``（多源探测）。
        timeout: 探测超时秒数。
    """
    normalized = (source or "auto").strip().lower()

    if normalized in {"torch", "auto"}:
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                free_bytes, _total = torch.cuda.mem_get_info()
                return free_bytes / 1024**3
            if normalized == "torch":
                return None
        except Exception as e:
            logger.warning("torch 显存查询失败: %s", e)
            if normalized == "torch":
                return None

    raw = probe("auto" if normalized == "auto" else "local", timeout=timeout)
    free_mb = raw.get("vram_free_mb")
    return (free_mb / 1024.0) if free_mb is not None else None


def has_vram_for(
    required_gb: float, *, source: str = "auto", timeout: float = 10.0
) -> Optional[bool]:
    """判断可用显存是否满足需求。

    Returns:
        ``True`` 满足 / ``False`` 不满足 / ``None`` 查不到（调用方自行决定放行或降级）。
    """
    free_gb = query_free_vram_gb(source=source, timeout=timeout)
    if free_gb is None:
        return None
    return free_gb >= float(required_gb)


def compute_capability(device: str = "auto") -> Optional[tuple[int, int]]:
    """返回 CUDA 设备的 compute capability ``(major, minor)``。

    - ``cpu`` / 无 CUDA / 进程内 torch 不可用 / 查询失败 → ``None``
    - 只依赖进程内 torch（nvidia-smi 不提供 cc，不为此再起子进程）

    Returns:
        ``(8, 6)`` / ``(7, 5)`` ...；未知时 ``None``（调用方自行决定保守档位）
    """
    target = resolve_device(device)
    if target == "cpu":
        return None
    try:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            return None
        index = 0
        if ":" in target:
            index = int(target.split(":", 1)[1])
        major, minor = torch.cuda.get_device_capability(index)
        return (int(major), int(minor))
    except Exception:
        return None


def supports_bf16(device: str = "auto") -> bool:
    """判断设备是否支持 bfloat16（依赖 compute capability >= 8.0，Ampere 及更新）。"""
    cc = compute_capability(device)
    return bool(cc and cc[0] >= 8)


def supports_fp8(device: str = "auto") -> bool:
    """判断设备是否支持 FP8（E4M3 / E5M2）。

    FP8 Tensor Core 自 Ada（sm_89）起提供，Hopper（sm_90+）完整支持：
    因此判定为 ``major >= 9`` 或 ``major == 8 and minor >= 9``。
    Turing（sm_75，如 Quadro RTX 8000）不支持。
    """
    cc = compute_capability(device)
    if not cc:
        return False
    major, minor = cc
    return major >= 9 or (major == 8 and minor >= 9)


def clear_cache() -> None:
    """清空本地探测缓存（测试 / 重新检测使用）。"""
    with _CACHE_LOCK:
        _CACHE["at"] = 0.0
        _CACHE["value"] = None
