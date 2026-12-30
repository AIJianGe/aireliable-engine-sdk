"""引擎侧模型清单（与平台「引擎详情 → 模型管理」同源同口径）。

平台侧的 ``core.model_file_checker`` 从 registry 读取 manifest 的
``models.model_files`` / ``models.variants`` 并扫描文件系统，输出
``ModelFileStatus`` / ``VariantStatus``。引擎自带 WebUI（如
``http://127.0.0.1:7009/ui/``）原先只能看到 ``/capabilities.variants`` 的
``available`` 布尔值，看不到「应下载哪些文件、期望多大、缺多少」。

本模块把同一份 manifest 数据 + 同一个 ``models_root`` 解析成**字段名完全对齐**
平台的结构，供 SDK 的 ``GET /models`` 与共享前端组件展示：

    files[]     ← 对齐 ModelFileStatus（expected_size / actual_size / ready /
                  placement_status / exclusive_group / ...）
    variants[]  ← 对齐 VariantStatus（available / missing_file_ids / ...）

判定规则与平台逐条一致：
    - ``format == "json"`` 的文件不参与检测（平台同样过滤）；
    - 大小匹配容忍 1%（``actual >= expected * 0.99``）；
    - ``format == "marker"`` 需 ``key_files`` 齐全；
    - ``optional`` 文件缺失不阻断；
    - 互斥组（``exclusive_group``）内只要有一个就绪，其余缺失不阻断
      ``all_ready``；
    - variant 的 ``missing_file_ids`` 跳过 json 文件，其余文件 ``blocks_startup``
      即视为缺失。

本模块只读，不做下载，也不依赖平台源码。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

# ===== 任务 79：随附元数据（auto）判定（与平台 model_file_checker 同值）=====
AUX_MAX_BYTES = 32 * 1024 * 1024
AUX_EXTENSIONS = {".json", ".txt", ".jinja", ".yaml", ".yml", ".model"}


# ===========================================================================
# manifest 读取
# ===========================================================================

def resolve_manifest_path(
    engine: Any = None,
    explicit: Optional[Path] = None,
) -> Optional[Path]:
    """定位引擎目录下的 ``manifest.yaml``。

    优先级：
        1. 显式传入路径
        2. 引擎类所在模块的目录（或其上 3 级目录）下的 ``manifest.yaml``
    """
    if explicit is not None:
        path = Path(explicit)
        return path if path.exists() else None

    module = getattr(type(engine), "__module__", "") if engine is not None else ""
    if not module:
        return None
    try:
        import sys

        mod = sys.modules.get(module)
        file = getattr(mod, "__file__", None)
        if not file:
            return None
        base = Path(file).resolve()
        for parent in list(base.parents)[:3]:
            candidate = parent / "manifest.yaml"
            if candidate.exists():
                return candidate
    except Exception:  # noqa: BLE001 定位失败不影响引擎运行
        return None
    return None


def load_manifest_models(manifest_path: Optional[Path]) -> dict:
    """读取 manifest.yaml 的 ``models`` 块（缺失/损坏时返回空 dict）。"""
    if manifest_path is None:
        return {}
    try:
        data = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8")) or {}
    except Exception as e:  # noqa: BLE001
        logger.warning("读取 manifest 失败（%s）：%s", manifest_path, e)
        return {}
    models = data.get("models") if isinstance(data, dict) else None
    return models if isinstance(models, dict) else {}


# ===========================================================================
# 工具函数（与平台口径一致）
# ===========================================================================

def _normalize_rel_path(path: str) -> str:
    """统一相对路径（反斜杠 → 正斜杠、去 ./ 前缀、去尾部斜杠）。"""
    if not path:
        return ""
    value = str(path).strip().replace("\\", "/")
    if value.startswith("./"):
        value = value[2:]
    return value.rstrip("/")


def _declared_size(mf: dict) -> Optional[int]:
    raw = mf.get("size_bytes")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _is_aux_metadata_file(mf: dict) -> bool:
    """随附元数据判定（platform ``is_aux_metadata_file`` 的等价实现）。"""
    explicit = mf.get("auto_download")
    if explicit is not None:
        return bool(explicit)
    fmt = mf.get("format") or ""
    if fmt in ("json", "marker"):
        return False
    size = _declared_size(mf)
    if size is not None and size > AUX_MAX_BYTES:
        return False
    return Path(mf.get("filename", "")).suffix.lower() in AUX_EXTENSIONS


def _build_location_index(models_root: Path) -> dict[str, list[str]]:
    """一次性扫描 models_root，建立 ``filename -> [相对路径]`` 索引。

    平台 ModelPlacementChecker 对每个文件单独 ``os.walk``；引擎 WebUI 一次请求
    要对几十个文件做检测，这里合并为一次遍历（跳过隐藏目录，与平台一致）。
    """
    index: dict[str, list[str]] = {}
    if not models_root.is_dir():
        return index
    try:
        for root, dirs, files in os.walk(models_root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            rel_root = Path(root)
            for name in files:
                try:
                    rel = (rel_root / name).relative_to(models_root).as_posix()
                except ValueError:
                    rel = name
                index.setdefault(name, []).append(rel)
    except OSError as e:  # noqa: BLE001
        logger.warning("扫描模型目录失败（%s）：%s", models_root, e)
    return index


def _placement(
    filename: str,
    expected_dir: str,
    expected_rel: str,
    index: dict[str, list[str]],
) -> tuple[str, str, str]:
    """判定位置状态，返回 ``(placement_status, actual_target_dir, message)``。"""
    paths = index.get(filename, [])
    if expected_rel in paths:
        # 期望位置已存在（同名文件可能散落在其它引擎目录，不能误判为位置错误）
        return "correct", expected_dir, ""

    candidates = [p for p in paths if p != expected_rel]
    if not candidates:
        return "missing", "", f"文件不存在（期望位置：{expected_rel}）"

    actual_rel = candidates[0]
    actual_dir = actual_rel.rsplit("/", 1)[0] if "/" in actual_rel else ""
    if expected_dir and actual_dir.startswith(expected_dir + "/"):
        return (
            "in_subdir",
            actual_dir,
            f"文件在 target_dir 子目录（期望 {expected_dir}/，实际 {actual_dir}/）",
        )
    return (
        "wrong_location",
        actual_dir,
        f"顶层目录错误（期望 {expected_dir}/，实际 {actual_dir}/）",
    )


def _check_file(
    mf: dict,
    models_root: Path,
    index: dict[str, list[str]],
) -> dict[str, Any]:
    """检测单个文件（字段名对齐平台 ``ModelFileStatus``）。"""
    file_id = mf.get("id", "")
    filename = mf.get("filename", "")
    target_dir_rel = _normalize_rel_path(mf.get("target_dir", ""))
    expected_size = _declared_size(mf) or 0
    source = mf.get("source") or {}
    role = mf.get("role", "")
    format_val = mf.get("format", "") or ""
    key_files = list(mf.get("key_files") or [])

    expected_dir_abs = models_root / target_dir_rel
    expected_abs = expected_dir_abs / filename
    expected_rel = (
        expected_abs.relative_to(models_root).as_posix()
        if models_root in expected_abs.parents
        else f"{target_dir_rel}/{filename}"
    )

    exists = expected_abs.exists()
    actual_size = 0
    size_matched = False
    if exists:
        try:
            actual_size = expected_abs.stat().st_size
            if expected_size > 0:
                size_matched = actual_size >= expected_size * 0.99
            else:
                size_matched = actual_size > 0
        except OSError as e:  # noqa: BLE001
            logger.warning("读取文件大小失败：%s（%s）", expected_abs, e)
            exists = False

    ready = exists and size_matched

    placement_status, actual_target_dir, placement_message = _placement(
        filename, target_dir_rel, expected_rel, index
    )

    # marker：标志文件存在但关键权重缺失 → 整仓未就绪
    missing_key_files: list[str] = []
    if format_val == "marker" and key_files and exists:
        for key_rel in key_files:
            if not (expected_dir_abs / key_rel).exists():
                missing_key_files.append(key_rel)
        if missing_key_files:
            ready = False
            placement_status = "incomplete_repo"
            placement_message = (
                f"标志文件存在但 {len(missing_key_files)} 个关键权重缺失"
                f"（需 snapshot_download 整仓）"
            )

    source_type = source.get("type", "")
    source_url = source.get("url", "")
    mirror_url = source.get("mirror_url", "")
    if (
        source_type == "huggingface"
        and source_url
        and not mirror_url
        and "huggingface.co" in source_url
    ):
        mirror_url = source_url.replace(
            "https://huggingface.co", "https://hf-mirror.com"
        )

    exclusive_group = mf.get("exclusive_group", "") or ""
    required_for = list(mf.get("required_for") or [])
    optional = bool(mf.get("optional", False))
    is_shared = (not exclusive_group) or (len(required_for) > 1)

    blocks_startup = (
        format_val != "json"
        and not optional
        and (placement_status != "correct" or not ready)
    )

    return {
        "file_id": file_id,
        "filename": filename,
        "target_path": str(expected_abs),
        "target_dir": target_dir_rel,
        "expected_size": expected_size,
        "actual_size": actual_size,
        "exists": exists,
        "size_matched": size_matched,
        "ready": ready,
        "blocks_startup": blocks_startup,
        "source_type": source_type,
        "source_url": source_url,
        "mirror_url": mirror_url,
        "repo_id": source.get("repo_id", ""),
        "description": mf.get("description", "") or "",
        "variant": mf.get("variant", "") or "",
        "role": role,
        "placement_status": placement_status,
        "expected_target_dir": target_dir_rel,
        "actual_target_dir": actual_target_dir,
        "placement_message": placement_message,
        "format": format_val,
        "key_files": key_files,
        "missing_key_files": missing_key_files,
        "exclusive_group": exclusive_group,
        "required_for": required_for,
        "is_shared": is_shared,
        "optional": optional,
        "auto_download": _is_aux_metadata_file(mf),
    }


def _variant_alias_text(alias: Any) -> str:
    """alias 兼容字符串 / 字符串列表（v0.3.8+）。"""
    if isinstance(alias, list):
        return " / ".join(str(a) for a in alias if a)
    return str(alias or "")


def _blocking_files(files: list[dict]) -> list[dict]:
    """返回阻断启动的文件（互斥组判定与平台一致）。"""
    groups: dict[str, list[dict]] = {}
    for f in files:
        if not f["blocks_startup"]:
            continue
        groups.setdefault(f["exclusive_group"], []).append(f)

    blocking: list[dict] = []
    for group, members in groups.items():
        if not group:
            blocking.extend(members)
        elif all(m["blocks_startup"] for m in members):
            blocking.extend(members)
    return blocking


# ===========================================================================
# 公共入口
# ===========================================================================

def build_model_inventory(
    manifest_models: dict,
    models_root: Path | str,
    *,
    engine_id: str = "",
    engine_name: str = "",
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """把 manifest ``models`` 块解析为「平台口径」的模型清单。

    Returns:
        dict: ``{engine_id, engine_name, manifest_path, models_root,
        model_layout, default_variant, summary, variants[], files[]}``
    """
    models_root = Path(models_root)
    manifest_models = manifest_models or {}

    raw_files = list(manifest_models.get("model_files") or [])
    json_ids = {
        mf.get("id", "")
        for mf in raw_files
        if (mf.get("format") or "") == "json"
    }
    # 与平台 check_engine 一致：format == "json" 不参与检测
    files_cfg = [
        mf for mf in raw_files if (mf.get("format") or "") != "json"
    ]

    index = _build_location_index(models_root) if files_cfg else {}
    files = [_check_file(mf, models_root, index) for mf in files_cfg]

    status_by_id = {f["file_id"]: f for f in files}

    variants: list[dict[str, Any]] = []
    for v in manifest_models.get("variants") or []:
        v_name = v.get("name", "")
        v_file_ids = list(v.get("model_file_ids") or [])
        missing_ids = [
            fid
            for fid in v_file_ids
            if fid not in json_ids
            and (fid not in status_by_id or status_by_id[fid]["blocks_startup"])
        ]
        alias_raw = v.get("alias", "")
        variants.append({
            "name": v_name,
            "alias": alias_raw,
            "alias_text": _variant_alias_text(alias_raw) or v_name,
            "base_model": v.get("base_model", "") or "",
            "precision": v.get("precision", "") or "",
            "loader": v.get("loader", "") or "",
            "vram_required": v.get("vram_required", "") or "",
            "available": len(missing_ids) == 0,
            "model_file_ids": v_file_ids,
            "missing_file_ids": missing_ids,
            "supports_mmproj": bool(v.get("supports_mmproj", False)),
            "path": v.get("path", "") or "",
            "description": v.get("description") or "",
            "ram_required_gb": v.get("ram_required_gb"),
            "disk_required_gb": v.get("disk_required_gb"),
            "low_vram_note": v.get("low_vram_note") or "",
            "schemes": list(v.get("schemes") or []),
            "default": v_name == (manifest_models.get("default_variant") or ""),
        })

    blocking = _blocking_files(files)
    ready_files = sum(1 for f in files if f["ready"])
    summary = {
        "file_count": len(files),
        "ready_files": ready_files,
        "missing_files": len(files) - ready_files,
        "size_mismatch_files": sum(
            1 for f in files if f["exists"] and not f["size_matched"]
        ),
        "total_expected_bytes": sum(f["expected_size"] for f in files),
        "total_actual_bytes": sum(f["actual_size"] for f in files),
        "variant_count": len(variants),
        "available_variants": sum(1 for v in variants if v["available"]),
        "all_files_ready": not blocking,
        "all_variants_available": (
            all(v["available"] for v in variants) if variants else True
        ),
    }

    return {
        "engine_id": engine_id,
        "engine_name": engine_name,
        "manifest_path": str(manifest_path) if manifest_path else "",
        "models_root": str(models_root),
        "model_layout": dict(manifest_models.get("model_layout") or {}),
        "default_variant": manifest_models.get("default_variant") or "",
        "summary": summary,
        "variants": variants,
        "files": files,
    }


def empty_inventory(
    *,
    engine_id: str = "",
    engine_name: str = "",
    models_root: Path | str = "",
    manifest_path: Path | str | None = None,
    message: str = "",
) -> dict[str, Any]:
    """manifest 缺失 / 未声明 models 时的空清单（前端可展示提示）。"""
    return {
        "engine_id": engine_id,
        "engine_name": engine_name,
        "manifest_path": str(manifest_path) if manifest_path else "",
        "models_root": str(models_root),
        "model_layout": {},
        "default_variant": "",
        "summary": {
            "file_count": 0,
            "ready_files": 0,
            "missing_files": 0,
            "size_mismatch_files": 0,
            "total_expected_bytes": 0,
            "total_actual_bytes": 0,
            "variant_count": 0,
            "available_variants": 0,
            "all_files_ready": True,
            "all_variants_available": True,
        },
        "variants": [],
        "files": [],
        "message": message,
    }
