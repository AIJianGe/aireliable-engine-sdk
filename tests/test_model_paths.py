"""任务 71 P1-A：``model_paths`` 单测。

覆盖：
    - variant 按 name / alias（str / list）解析
    - 未知 / 空 variant、缺失 models 块 → ``ValueError``
    - ``resolve_model_paths`` 路径拼接（target_dir + filename）与 path 兜底
    - ``check_model_files``：缺失 / 空文件 / size_bytes 1% 容差 / json+optional 跳过
    - marker：目录型标志、key_files 整仓就绪性
    - 真实 manifest 回归（qwen_image_21 / ltx25，空 models_root 下全量缺失）
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from aireliable_engine.model_paths import check_model_files, resolve_model_paths

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 合成 manifest
# ---------------------------------------------------------------------------


def make_manifest() -> dict:
    """最小 manifest：3 类 variant + 6 个 model_files 条目。"""
    return {
        "models": {
            "model_layout": {"base": "image/demo/"},
            "default_variant": "demo-fp16",
            "variants": [
                {
                    "name": "demo-fp16",
                    "alias": ["demo-fp", "demo"],
                    "precision": "fp16",
                    "path": "image/demo/checkpoints/model.safetensors",
                    "model_file_ids": ["main", "vae", "te-config", "opt-lora"],
                },
                {
                    "name": "demo-marker",
                    "alias": "demo-marker-alias",
                    "precision": "bf16",
                    "path": "image/demo/diffusers",
                    "model_file_ids": ["marker-dir", "marker-shared"],
                },
                {
                    "name": "demo-path-only",
                    "precision": "fp16",
                    "path": "image/demo/legacy",
                },
                {
                    "name": "demo-dangling",
                    "precision": "fp16",
                    "path": "image/demo/dangling",
                    "model_file_ids": ["ghost"],
                },
            ],
            "model_files": [
                {
                    "id": "main",
                    "role": "main",
                    "filename": "model.safetensors",
                    "target_dir": "image/demo/checkpoints",
                },
                {
                    "id": "vae",
                    "role": "vae",
                    "filename": "vae.safetensors",
                    "target_dir": "image/demo/checkpoints",
                    "size_bytes": 1000,
                },
                {
                    "id": "te-config",
                    "role": "config",
                    "filename": "config.json",
                    "target_dir": "image/demo/te",
                    "format": "json",
                },
                {
                    "id": "opt-lora",
                    "role": "lora",
                    "filename": "lora.safetensors",
                    "target_dir": "image/demo/loras",
                    "optional": True,
                    "size_bytes": 500,
                },
                {
                    "id": "marker-dir",
                    "role": "main",
                    "filename": "transformer/",
                    "target_dir": "image/demo/diffusers",
                    "format": "marker",
                    "key_files": ["transformer/config.json"],
                    "exclusive_group": "demo-transformer",
                },
                {
                    "id": "marker-shared",
                    "role": "config",
                    "filename": "model_index.json",
                    "target_dir": "image/demo/diffusers",
                    "format": "marker",
                    "key_files": ["scheduler/scheduler_config.json"],
                },
            ],
        }
    }


def write_file(path: Path, size: int = 16) -> None:
    """在指定路径写入固定大小文件（自动建父目录）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


@pytest.fixture
def models_root(tmp_path: Path) -> Path:
    return tmp_path


# ---------------------------------------------------------------------------
# resolve_model_paths
# ---------------------------------------------------------------------------


def test_resolve_by_name(models_root: Path):
    """按 name 解析：variant 主路径 + 每个 model_file_id 的绝对路径。"""
    paths = resolve_model_paths(make_manifest(), "demo-fp16", models_root)

    assert paths["demo-fp16"] == models_root / "image/demo/checkpoints/model.safetensors"
    assert paths["main"] == models_root / "image/demo/checkpoints/model.safetensors"
    assert paths["vae"] == models_root / "image/demo/checkpoints/vae.safetensors"
    assert paths["te-config"] == models_root / "image/demo/te/config.json"
    assert paths["opt-lora"] == models_root / "image/demo/loras/lora.safetensors"
    assert len(paths) == 5


def test_resolve_by_string_alias(models_root: Path):
    """alias 为 str 时可按 alias 解析。"""
    paths = resolve_model_paths(make_manifest(), "demo-marker-alias", models_root)

    assert paths["demo-marker"] == models_root / "image/demo/diffusers"
    assert paths["marker-dir"] == models_root / "image/demo/diffusers" / "transformer"


def test_resolve_by_list_alias(models_root: Path):
    """alias 为 list[str] 时任一项可命中。"""
    assert "main" in resolve_model_paths(make_manifest(), "demo-fp", models_root)
    assert "main" in resolve_model_paths(make_manifest(), "demo", models_root)


def test_resolve_unknown_variant_raises(models_root: Path):
    with pytest.raises(ValueError, match="未知 variant"):
        resolve_model_paths(make_manifest(), "nope", models_root)


def test_resolve_empty_variant_raises(models_root: Path):
    with pytest.raises(ValueError, match="variant 不能为空"):
        resolve_model_paths(make_manifest(), "", models_root)


def test_resolve_missing_models_block_raises(models_root: Path):
    with pytest.raises(ValueError, match="models"):
        resolve_model_paths({}, "demo-fp16", models_root)


def test_resolve_path_fallback_without_file_ids(models_root: Path):
    """variant 未声明 model_file_ids → 仅返回 models_root / path。"""
    paths = resolve_model_paths(make_manifest(), "demo-path-only", models_root)

    assert paths == {"demo-path-only": models_root / "image/demo/legacy"}


def test_resolve_unknown_file_id_raises(models_root: Path):
    with pytest.raises(ValueError, match="未声明的 model_file id"):
        resolve_model_paths(make_manifest(), "demo-dangling", models_root)


def test_resolve_accepts_str_models_root(models_root: Path):
    paths = resolve_model_paths(make_manifest(), "demo-fp16", str(models_root))
    assert paths["main"] == models_root / "image/demo/checkpoints/model.safetensors"


# ---------------------------------------------------------------------------
# check_model_files
# ---------------------------------------------------------------------------


def test_check_all_ready_skips_json_and_optional(models_root: Path):
    """json 配置文件 / optional 组件缺失不参与判定。"""
    write_file(models_root / "image/demo/checkpoints/model.safetensors")
    write_file(models_root / "image/demo/checkpoints/vae.safetensors", 1000)

    assert check_model_files(make_manifest(), "demo-fp16", models_root) == []


def test_check_missing_file(models_root: Path):
    write_file(models_root / "image/demo/checkpoints/vae.safetensors", 1000)

    assert check_model_files(make_manifest(), "demo-fp16", models_root) == ["main"]


def test_check_zero_byte_file(models_root: Path):
    """0 字节文件视为下载中断。"""
    write_file(models_root / "image/demo/checkpoints/model.safetensors")
    write_file(models_root / "image/demo/checkpoints/vae.safetensors", 0)

    assert check_model_files(make_manifest(), "demo-fp16", models_root) == ["vae"]


def test_check_size_tolerance(models_root: Path):
    """size_bytes 按 1% 容差：990 / 1000 通过，989 / 1000 缺失。"""
    write_file(models_root / "image/demo/checkpoints/model.safetensors")

    write_file(models_root / "image/demo/checkpoints/vae.safetensors", 990)
    assert check_model_files(make_manifest(), "demo-fp16", models_root) == []

    write_file(models_root / "image/demo/checkpoints/vae.safetensors", 989)
    assert check_model_files(make_manifest(), "demo-fp16", models_root) == ["vae"]


def test_check_marker_directory(models_root: Path):
    """目录型 marker：目录非空 + key_files 齐全即就绪；空目录视为缺失。"""
    diffusers = models_root / "image/demo/diffusers"
    write_file(diffusers / "transformer" / "config.json")
    write_file(diffusers / "model_index.json")
    write_file(diffusers / "scheduler" / "scheduler_config.json")

    assert check_model_files(make_manifest(), "demo-marker", models_root) == []

    # 清空 transformer 目录 → 标志目录为空
    (diffusers / "transformer" / "config.json").unlink()
    assert check_model_files(make_manifest(), "demo-marker", models_root) == ["marker-dir"]


def test_check_marker_missing_key_file(models_root: Path):
    """marker 标志文件存在但关键权重缺失 → 未就绪。"""
    diffusers = models_root / "image/demo/diffusers"
    write_file(diffusers / "transformer" / "config.json")
    write_file(diffusers / "model_index.json")  # scheduler/... 缺失

    assert check_model_files(make_manifest(), "demo-marker", models_root) == ["marker-shared"]


def test_check_unknown_file_id_reported_missing(models_root: Path):
    """variant 引用未声明的 id → 计为缺失（与平台口径一致）。"""
    assert check_model_files(make_manifest(), "demo-dangling", models_root) == ["ghost"]


def test_check_without_file_ids_returns_empty(models_root: Path):
    assert check_model_files(make_manifest(), "demo-path-only", models_root) == []


def test_check_unknown_variant_raises(models_root: Path):
    with pytest.raises(ValueError, match="未知 variant"):
        check_model_files(make_manifest(), "nope", models_root)


# ---------------------------------------------------------------------------
# 真实 manifest 回归（qwen_image_21 / ltx25）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "engine_id",
    ["qwen_image_21_feeb8130", "ltx25_video_b9c4d2e1"],
)
def test_real_manifest_missing_ids(engine_id: str, models_root: Path):
    """空 models_root 下，默认 variant 的缺失清单 == 其 model_file_ids。"""
    manifest_path = _REPO_ROOT / "engines" / engine_id / "manifest.yaml"
    if not manifest_path.exists():
        pytest.skip(f"仓库内无 {engine_id}/manifest.yaml")

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    default_variant = manifest["models"]["default_variant"]
    variant = next(
        v for v in manifest["models"]["variants"] if v["name"] == default_variant
    )
    file_ids = list(variant["model_file_ids"])

    assert check_model_files(manifest, default_variant, models_root) == file_ids
    assert set(resolve_model_paths(manifest, default_variant, models_root)) == {
        default_variant,
        *file_ids,
    }


def test_real_manifest_alias_matches_name(models_root: Path):
    """qwen_image_21：alias 与 name 解析到同一 variant。"""
    manifest_path = _REPO_ROOT / "engines" / "qwen_image_21_feeb8130" / "manifest.yaml"
    if not manifest_path.exists():
        pytest.skip("仓库内无 qwen_image_21/manifest.yaml")

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    default_variant = manifest["models"]["default_variant"]
    variant = next(
        v for v in manifest["models"]["variants"] if v["name"] == default_variant
    )
    alias = variant["alias"]
    if isinstance(alias, list):
        alias = alias[0]

    assert resolve_model_paths(manifest, alias, models_root) == resolve_model_paths(
        manifest, default_variant, models_root
    )
