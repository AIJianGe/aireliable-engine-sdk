"""设备探测 SDK 单元测试（任务 71 / T1.3）。

覆盖：
    - local 模式：nvidia-smi 正常 / PATH 缺失绝对路径兜底 / 仅 nvcuda.dll /
      三源全失败 / 超时 / 进程内 torch 兜底 / venv python 兜底
    - 缓存 TTL 与 force 刷新
    - platform 模式：engine_id 走 torch_status、无 engine_id 走 system_info、
      请求失败回退 local
    - resolve_device / query_free_vram_gb / has_vram_for / supports_bf16
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from aireliable_engine import device


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """清空平台环境变量并重置缓存，保证每个用例从纯 local 模式开始。"""
    for name in (
        "AIRELIABLE_CORE_URL",
        "AIRELIABLE_ENGINE_ID",
        "AIRELIABLE_DEVICE_POLICY",
    ):
        monkeypatch.delenv(name, raising=False)
    device.clear_cache()
    yield
    device.clear_cache()


def _ok(stdout: str) -> MagicMock:
    mock = MagicMock()
    mock.returncode = 0
    mock.stdout = stdout
    mock.stderr = ""
    return mock


_QUERY_CSV = "NVIDIA GeForce RTX 4090, 580.65.02, 24564, 23000\n"
_FULL_OUTPUT = (
    "| NVIDIA-SMI 580.65.02    Driver Version: 580.65.02    CUDA Version: 13.2     |\n"
)


def _patch_candidates():
    return patch("aireliable_engine.device._nvidia_smi_candidates", return_value=["nvidia-smi"])


# ===== local 模式 =====


def test_local_nvidia_smi_ok():
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run",
        side_effect=[_ok(_QUERY_CSV), _ok(_FULL_OUTPUT)],
    ), patch("aireliable_engine.device._has_nvcuda_dll", return_value=True):
        result = device.probe(mode="local")

    assert result["gpu_present"] is True
    assert result["source"] == "nvidia_smi"
    assert result["device_name"] == "NVIDIA GeForce RTX 4090"
    assert result["driver_version"] == "580.65.02"
    assert result["cuda_driver_version"] == "13.2"
    assert result["vram_total_mb"] == 24564
    assert result["vram_free_mb"] == 23000
    assert result["probe_errors"] == []


def test_local_path_missing_falls_back_to_absolute_path():
    candidates = ["nvidia-smi", r"C:\Windows\System32\nvidia-smi.exe"]
    with patch(
        "aireliable_engine.device._nvidia_smi_candidates", return_value=candidates
    ), patch(
        "aireliable_engine.device.subprocess.run",
        side_effect=[
            FileNotFoundError(),
            _ok(_QUERY_CSV),
            FileNotFoundError(),
            _ok(_FULL_OUTPUT),
        ],
    ) as run_mock, patch(
        "aireliable_engine.device._has_nvcuda_dll", return_value=True
    ):
        result = device.probe(mode="local")

    assert result["source"] == "nvidia_smi"
    assert result["cuda_driver_version"] == "13.2"
    assert run_mock.call_count == 4


def test_local_nvcuda_dll_only():
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run", side_effect=FileNotFoundError()
    ), patch(
        "aireliable_engine.device._probe_inprocess_torch", return_value=None
    ), patch("aireliable_engine.device._has_nvcuda_dll", return_value=True):
        result = device.probe(mode="local")

    assert result["gpu_present"] is True
    assert result["source"] == "nvcuda_dll"
    assert result["nvidia_smi_available"] is False
    assert result["driver_version"] == ""
    assert result["probe_errors"]


def test_local_all_sources_failed():
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run", side_effect=FileNotFoundError()
    ), patch(
        "aireliable_engine.device._probe_inprocess_torch", return_value=None
    ), patch("aireliable_engine.device._has_nvcuda_dll", return_value=False):
        result = device.probe(mode="local")

    assert result["gpu_present"] is False
    assert result["source"] == "none"
    assert any(
        "FileNotFoundError" in e.get("error", "") for e in result["probe_errors"]
    )


def test_local_timeout_recorded():
    timeout = subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=10.0)
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run", side_effect=timeout
    ), patch(
        "aireliable_engine.device._probe_inprocess_torch", return_value=None
    ), patch("aireliable_engine.device._has_nvcuda_dll", return_value=False):
        result = device.probe(mode="local")

    assert result["gpu_present"] is False
    assert any("TimeoutExpired" in e.get("error", "") for e in result["probe_errors"])


def test_local_inprocess_torch_fallback():
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run", side_effect=FileNotFoundError()
    ), patch(
        "aireliable_engine.device._probe_inprocess_torch",
        return_value={
            "available": True,
            "device_name": "NVIDIA GeForce RTX 4090",
            "vram_total_mb": 24564,
            "vram_free_mb": 20000,
        },
    ), patch("aireliable_engine.device._has_nvcuda_dll", return_value=False):
        result = device.probe(mode="local")

    assert result["gpu_present"] is True
    assert result["source"] == "torch"
    assert result["device_name"] == "NVIDIA GeForce RTX 4090"
    assert result["vram_total_mb"] == 24564


def test_local_venv_python_fallback():
    """当前进程 import 不到 torch 时，回退引擎 venv 的 python。"""
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run", side_effect=FileNotFoundError()
    ), patch(
        "aireliable_engine.device._probe_inprocess_torch", return_value=None
    ), patch(
        "aireliable_engine.device._probe_via_torch_python",
        return_value={"device_name": "RTX 4090", "vram_total_mb": 24564},
    ) as torch_mock, patch(
        "aireliable_engine.device._has_nvcuda_dll", return_value=False
    ):
        result = device.probe(mode="local", env_path=Path("/fake/env"))

    assert result["source"] == "torch"
    assert result["device_name"] == "RTX 4090"
    torch_mock.assert_called_once()


def test_parse_query_csv():
    """nvidia-smi CSV 解析（含空输出）。"""
    parsed = device._parse_query_csv(_QUERY_CSV)
    assert parsed["device_name"] == "NVIDIA GeForce RTX 4090"
    assert parsed["driver_version"] == "580.65.02"
    assert parsed["vram_total_mb"] == 24564
    assert parsed["vram_free_mb"] == 23000
    assert device._parse_query_csv("") == {}


def test_probe_system_excludes_torch():
    """probe_system 只探系统层：返回 smi_ok / nvcuda_dll 等字段，不含 gpu_present。"""
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run",
        side_effect=[_ok(_QUERY_CSV), _ok(_FULL_OUTPUT)],
    ), patch("aireliable_engine.device._has_nvcuda_dll", return_value=True), patch(
        "aireliable_engine.device._probe_inprocess_torch"
    ) as torch_mock:
        system = device.probe_system()

    assert system["smi_ok"] is True
    assert system["device_name"] == "NVIDIA GeForce RTX 4090"
    assert system["cuda_driver_version"] == "13.2"
    assert "gpu_present" not in system
    torch_mock.assert_not_called()


def test_cache_ttl_and_force_refresh():
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run",
        side_effect=[_ok(_QUERY_CSV), _ok(_FULL_OUTPUT)] * 2,
    ) as run_mock, patch("aireliable_engine.device._has_nvcuda_dll", return_value=True):
        first = device.probe(mode="local")
        calls_after_first = run_mock.call_count
        second = device.probe(mode="local")

    assert second["device_name"] == first["device_name"]
    assert run_mock.call_count == calls_after_first

    device.clear_cache()
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run",
        side_effect=[_ok(_QUERY_CSV), _ok(_FULL_OUTPUT)],
    ) as run_mock2, patch("aireliable_engine.device._has_nvcuda_dll", return_value=True):
        device.probe(mode="local", force=True)

    assert run_mock2.call_count == 2


# ===== platform 模式 =====


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_platform_mode_with_engine_id(monkeypatch):
    monkeypatch.setenv("AIRELIABLE_CORE_URL", "http://127.0.0.1:8001")
    monkeypatch.setenv("AIRELIABLE_ENGINE_ID", "indextts2_b7c3d9e1")
    payload = {
        "system_cuda": "13.2",
        "gpu_probe": {
            "gpu_present": True,
            "source": "nvidia_smi",
            "device_name": "NVIDIA GeForce RTX 4090",
            "driver_version": "580.65.02",
            "cuda_driver_version": "13.2",
            "torch_cuda_version": "12.8",
            "vram_total_mb": 24564,
            "vram_free_mb": 22000,
            "nvidia_smi_available": True,
            "probe_errors": [],
        },
    }
    seen = {}

    def fake_get(url, timeout=None):
        seen["url"] = url
        return _FakeResponse(payload)

    monkeypatch.setattr(httpx, "get", fake_get)
    result = device.probe(mode="platform")

    assert seen["url"].endswith("/engines/indextts2_b7c3d9e1/torch_status")
    assert result["source"] == "platform"
    assert result["gpu_present"] is True
    assert result["device_name"] == "NVIDIA GeForce RTX 4090"
    assert result["vram_free_mb"] == 22000


def test_platform_mode_without_engine_id(monkeypatch):
    monkeypatch.setenv("AIRELIABLE_CORE_URL", "http://127.0.0.1:8001")
    payload = {
        "gpu_detected": True,
        "gpu_name": "RTX 4090",
        "driver_version": "580.65.02",
        "gpu_vram_gb": 24,
        "gpu_free_vram_gb": 21.5,
    }
    seen = {}

    def fake_get(url, timeout=None):
        seen["url"] = url
        return _FakeResponse(payload)

    monkeypatch.setattr(httpx, "get", fake_get)
    result = device.probe(mode="platform")

    assert seen["url"].endswith("/system/info")
    assert result["gpu_present"] is True
    assert result["vram_total_mb"] == 24 * 1024
    assert result["vram_free_mb"] == int(21.5 * 1024)


def test_platform_failure_falls_back_to_local(monkeypatch):
    monkeypatch.setenv("AIRELIABLE_CORE_URL", "http://127.0.0.1:8001")

    def fake_get(url, timeout=None):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", fake_get)
    with _patch_candidates(), patch(
        "aireliable_engine.device.subprocess.run",
        side_effect=[_ok(_QUERY_CSV), _ok(_FULL_OUTPUT)],
    ), patch("aireliable_engine.device._has_nvcuda_dll", return_value=True):
        result = device.probe(mode="auto")

    assert result["source"] == "nvidia_smi"
    assert result["probe_errors"][0]["stage"] == "platform"


# ===== 设备显示名 =====


def test_get_device_name_cpu():
    assert device.get_device_name("cpu") == "CPU"


def test_get_device_name_from_torch(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda index=0: "NVIDIA GeForce RTX 4090",
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda:0")

    assert device.get_device_name() == "NVIDIA GeForce RTX 4090"


def test_get_device_name_falls_back_to_probe(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # 模拟进程内没有 torch
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")
    monkeypatch.setattr(
        device, "_probe_system_layer", lambda *a, **k: {"device_name": "Quadro RTX 8000"}
    )

    assert device.get_device_name("cuda") == "Quadro RTX 8000"


# ===== 设备策略 =====


def test_resolve_device_cpu():
    assert device.resolve_device("cpu") == "cpu"


def test_resolve_device_cuda_forms():
    assert device.resolve_device("gpu") == "cuda"
    assert device.resolve_device("cuda") == "cuda"
    assert device.resolve_device("cuda:1") == "cuda:1"


def _fake_torch(cuda_available: bool):
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda_available)
    )


def test_resolve_device_cuda_index(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    assert device.resolve_device("auto", cuda_index=0) == "cuda:0"


def test_resolve_device_cpu_in_auto_without_gpu(monkeypatch):
    # auto 只看进程内 torch：torch 报告无 CUDA → cpu（不参考 nvidia-smi）
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(False))
    assert device.resolve_device("auto") == "cpu"


def test_resolve_device_cpu_when_torch_missing(monkeypatch):
    # torch 不可导入 → cpu（即使系统层能看到卡，也不能交给无 CUDA 的 torch）
    monkeypatch.setitem(sys.modules, "torch", None)
    assert device.resolve_device("auto") == "cpu"


def test_resolve_device_uses_env_policy(monkeypatch):
    monkeypatch.setenv("AIRELIABLE_DEVICE_POLICY", "cpu")
    assert device.resolve_device() == "cpu"


def test_resolve_device_env_can_be_overridden(monkeypatch):
    monkeypatch.setenv("AIRELIABLE_DEVICE_POLICY", "cpu")
    assert device.resolve_device("gpu") == "cuda"


# ===== 显存查询 =====


def test_query_free_vram_gb_from_probe():
    with patch.object(
        device, "probe", return_value={"vram_free_mb": 20480}
    ) as probe_mock:
        free = device.query_free_vram_gb(source="probe")

    assert free == pytest.approx(20.0)
    probe_mock.assert_called_once()


def test_query_free_vram_gb_unknown():
    with patch.object(device, "probe", return_value={"vram_free_mb": None}):
        assert device.query_free_vram_gb(source="probe") is None


def test_has_vram_for_tristate():
    with patch.object(device, "query_free_vram_gb", return_value=8.0):
        assert device.has_vram_for(6.0) is True
        assert device.has_vram_for(12.0) is False
    with patch.object(device, "query_free_vram_gb", return_value=None):
        assert device.has_vram_for(6.0) is None


# ===== dtype 能力 =====


def test_supports_bf16_cpu():
    assert device.supports_bf16("cpu") is False


def test_supports_bf16_ampere(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda index=0: (8, 6),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.supports_bf16() is True


def test_supports_bf16_turing(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda index=0: (7, 5),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.supports_bf16() is False


def _fake_cc_torch(cc, seen: dict | None = None, cuda_available: bool = True):
    """构造带 get_device_capability 的假 torch，并把调用索引记到 seen["index"]。"""

    def get_device_capability(index=0):
        if seen is not None:
            seen["index"] = index
        return cc

    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda_available,
            get_device_capability=get_device_capability,
        )
    )


# ===== compute_capability =====


def test_compute_capability_cpu():
    assert device.compute_capability("cpu") is None


def test_compute_capability_torch_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.compute_capability() is None


def test_compute_capability_cuda_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_cc_torch((8, 6), cuda_available=False))
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.compute_capability() is None


def test_compute_capability_ampere(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_cc_torch((8, 6)))
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.compute_capability() == (8, 6)


def test_compute_capability_passes_cuda_index(monkeypatch):
    seen: dict = {}
    monkeypatch.setitem(sys.modules, "torch", _fake_cc_torch((7, 5), seen=seen))
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda:1")

    assert device.compute_capability() == (7, 5)
    assert seen["index"] == 1


def test_compute_capability_query_failure(monkeypatch):
    def boom(index=0):
        raise RuntimeError("driver error")

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=boom)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.compute_capability() is None


# ===== supports_fp8 =====


def test_supports_fp8_cpu():
    assert device.supports_fp8("cpu") is False


def test_supports_fp8_turing(monkeypatch):
    # Quadro RTX 8000（sm_75）：无 FP8 Tensor Core
    monkeypatch.setitem(sys.modules, "torch", _fake_cc_torch((7, 5)))
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.supports_fp8() is False


def test_supports_fp8_ampere_non_ada(monkeypatch):
    # sm_86（Ampere 消费级）不支持 FP8
    monkeypatch.setitem(sys.modules, "torch", _fake_cc_torch((8, 6)))
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.supports_fp8() is False


def test_supports_fp8_ada(monkeypatch):
    # sm_89（Ada，L40S / RTX 4090）支持 FP8
    monkeypatch.setitem(sys.modules, "torch", _fake_cc_torch((8, 9)))
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.supports_fp8() is True


def test_supports_fp8_hopper(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_cc_torch((9, 0)))
    monkeypatch.setattr(device, "resolve_device", lambda *a, **k: "cuda")

    assert device.supports_fp8() is True
