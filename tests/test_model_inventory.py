"""v0.5.0：引擎侧模型清单（GET /models）单测。

覆盖：
    - manifest.models → files/variants 字段名与平台 ModelFileChecker 一致
    - 未下载文件给出 expected_size / available=false / missing_file_ids
    - 1% 大小容差、json 文件过滤、optional 不阻断
    - ``GET /models`` 与共享组件 ``GET /sdk/model-inventory.js``
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aireliable_engine import CapabilitiesResponse, VariantInfo
from aireliable_engine.model_inventory import build_model_inventory
from aireliable_engine.server import build_engine_app


MANIFEST = """
engine_id: mock
models:
  model_layout:
    base: image/demo/
  default_variant: v1
  variants:
    - name: v1
      alias: Demo-Q4
      precision: q4_k_m
      loader: gguf
      vram_required: 8GB
      path: image/demo/demo-q4.gguf
      model_file_ids: [main-q4, shared-vae, cfg-json]
    - name: v2
      alias: Demo-FP
      precision: bf16
      loader: diffusers
      vram_required: 16GB
      path: image/demo/demo-fp.safetensors
      model_file_ids: [main-fp, shared-vae, cfg-json]
  model_files:
    - id: main-q4
      role: main
      exclusive_group: demo-main
      filename: demo-q4.gguf
      target_dir: image/demo/
      size_bytes: 4000000000
    - id: main-fp
      role: main
      exclusive_group: demo-main
      filename: demo-fp.safetensors
      target_dir: image/demo/
      size_bytes: 8000000000
    - id: shared-vae
      role: vae
      filename: vae.safetensors
      target_dir: image/demo/vae/
      size_bytes: 1000000
    - id: cfg-json
      role: config
      format: json
      filename: config.json
      target_dir: image/demo/vae/
      size_bytes: 100
"""


def _write_manifest(root: Path) -> Path:
    path = root / "manifest.yaml"
    path.write_text(MANIFEST, encoding="utf-8")
    return path


def test_missing_files_report_expected_sizes(tmp_path: Path):
    models_root = tmp_path / "models"
    inv = build_model_inventory(
        {
            "model_layout": {"base": "image/demo/"},
            "default_variant": "v1",
            "variants": [
                {
                    "name": "v1",
                    "alias": "Demo-Q4",
                    "precision": "q4_k_m",
                    "path": "image/demo/demo-q4.gguf",
                    "model_file_ids": ["main-q4", "shared-vae", "cfg-json"],
                }
            ],
            "model_files": [
                {
                    "id": "main-q4",
                    "role": "main",
                    "filename": "demo-q4.gguf",
                    "target_dir": "image/demo/",
                    "size_bytes": 4000000000,
                },
                {
                    "id": "shared-vae",
                    "role": "vae",
                    "filename": "vae.safetensors",
                    "target_dir": "image/demo/vae/",
                    "size_bytes": 1000000,
                },
                {
                    "id": "cfg-json",
                    "role": "config",
                    "format": "json",
                    "filename": "config.json",
                    "target_dir": "image/demo/vae/",
                },
            ],
        },
        models_root,
        engine_id="mock",
    )

    # json 文件被过滤（与平台 check_engine 一致）
    assert [f["file_id"] for f in inv["files"]] == ["main-q4", "shared-vae"]
    assert inv["files"][0]["expected_size"] == 4000000000
    assert inv["files"][0]["exists"] is False
    assert inv["files"][0]["ready"] is False
    assert inv["files"][0]["placement_status"] == "missing"

    variant = inv["variants"][0]
    assert variant["available"] is False
    assert variant["missing_file_ids"] == ["main-q4", "shared-vae"]
    assert variant["model_file_ids"] == ["main-q4", "shared-vae", "cfg-json"]

    assert inv["summary"]["file_count"] == 2
    assert inv["summary"]["ready_files"] == 0
    assert inv["summary"]["available_variants"] == 0


def test_size_tolerance_and_ready(tmp_path: Path):
    models_root = tmp_path / "models"
    target = models_root / "image" / "demo"
    target.mkdir(parents=True)
    # 99.5% → 在 1% 容差内
    (target / "demo-q4.gguf").write_bytes(b"x" * 3980000)

    inv = build_model_inventory(
        {
            "variants": [],
            "model_files": [
                {
                    "id": "main-q4",
                    "role": "main",
                    "filename": "demo-q4.gguf",
                    "target_dir": "image/demo/",
                    "size_bytes": 4000000,
                }
            ],
        },
        models_root,
    )
    f = inv["files"][0]
    assert f["exists"] is True
    assert f["actual_size"] == 3980000
    assert f["size_matched"] is True
    assert f["ready"] is True


def test_optional_file_does_not_block_variant(tmp_path: Path):
    inv = build_model_inventory(
        {
            "variants": [
                {
                    "name": "v1",
                    "precision": "bf16",
                    "path": "image/demo/main.bin",
                    "model_file_ids": ["main", "extra"],
                }
            ],
            "model_files": [
                {
                    "id": "main",
                    "role": "main",
                    "filename": "main.bin",
                    "target_dir": "image/demo/",
                    "size_bytes": 1000,
                },
                {
                    "id": "extra",
                    "role": "lora",
                    "filename": "extra.safetensors",
                    "target_dir": "image/demo/",
                    "size_bytes": 1000,
                    "optional": True,
                },
            ],
        },
        tmp_path / "models",
    )
    variant = inv["variants"][0]
    # 两个文件都缺，但 extra 是 optional → 只缺 main
    assert variant["missing_file_ids"] == ["main"]
    assert variant["available"] is False


class FakeConfig:
    engine_id = "mock"
    engine_name = "Mock"
    log_level = "INFO"
    log_dir = None
    host = "127.0.0.1"
    port = 7001

    def __init__(self, models_root: Path):
        self.models_root = models_root


def test_models_endpoint_and_shared_component(mock_engine, tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    config = FakeConfig(tmp_path / "models")
    app = build_engine_app(
        lambda _cfg: mock_engine,
        config=config,
        manifest_path=manifest,
    )
    with TestClient(app) as client:
        resp = client.get("/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["engine_id"] == "mock"
        assert data["summary"]["file_count"] == 3  # json 已过滤
        assert len(data["variants"]) == 2
        assert data["variants"][0]["missing_file_ids"] == ["main-q4", "shared-vae"]

        js = client.get("/sdk/model-inventory.js")
        assert js.status_code == 200
        assert "sdk-model-inventory" in js.text


def test_capabilities_uses_manifest_availability(mock_engine, tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    config = FakeConfig(tmp_path / "models")

    async def _caps():
        return CapabilitiesResponse(
            engine_id="mock",
            engine_name="Mock",
            capability="text-to-image",
            type="image",
            variants=[
                VariantInfo(
                    name="v2",
                    base_model="demo",
                    precision="bf16",
                    loader="diffusers",
                    vram_required="12GB",
                    available=True,
                )
            ],
        )

    mock_engine._capabilities_impl = _caps
    app = build_engine_app(
        lambda _cfg: mock_engine,
        config=config,
        manifest_path=manifest,
    )
    with TestClient(app) as client:
        variants = client.get("/capabilities").json()["variants"]
    # 平台口径：main-fp 未下载 → 不可用；vram 以 manifest 为准
    assert variants[0]["available"] is False
    assert variants[0]["missing_file_ids"] == ["main-fp", "shared-vae"]
    assert variants[0]["vram_required"] == "16GB"
    assert variants[0]["alias"] == "Demo-FP"


@pytest.mark.parametrize("path", ["/models", "/sdk/model-inventory.js"])
def test_models_available_without_manifest(mock_engine, path: str, tmp_path: Path):
    """无 manifest 时 /models 返回空清单而不是 404（前端可展示提示）。"""
    app = build_engine_app(
        lambda _cfg: mock_engine,
        config=FakeConfig(tmp_path / "models"),
    )
    with TestClient(app) as client:
        resp = client.get(path)
    assert resp.status_code == 200
