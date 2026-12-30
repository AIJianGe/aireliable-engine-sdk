"""variant / 模型路径解析（任务 71 P1-A）。

把「variant → 模型文件绝对路径」与「variant → 缺失文件 ID」两件事从引擎各自的
``model_scanner`` 收敛到 SDK，并与平台 ``core.model_file_checker`` 的
``missing_file_ids`` 口径保持一致：

    - variant 按 ``name`` **或** ``alias``（str / list）定位；未知 variant 抛 ``ValueError``
    - 文件清单来自 ``models.variants[].model_file_ids``；
      variant 未声明 ids 时退回 ``models.variants[].path``（可能指向目录）
    - 文件绝对路径 = ``models_root / model_files[].target_dir / model_files[].filename``
    - 缺失判定（与平台 ``ModelFileStatus.blocks_startup`` 对齐）：
        * 文件不存在
        * 显式声明了 ``size_bytes`` 且实际大小 < 99%（1% 容差，防 HF 偶发微差）
        * 空文件（0 字节）视为未就绪（平台在未声明 size 时会漏判，SDK 侧收紧）
        * ``format: marker`` 的标志文件存在但 ``key_files`` 有缺失 → 未就绪
        * ``format: json`` 的配置文件 / ``optional: true`` 的可选组件不参与缺失判定
    - 目录型 marker（如 ltx25 ``filename: transformer/``）：目录非空即视为标志就绪，
      再校验 ``key_files``

典型用法：

    manifest = yaml.safe_load(Path("manifest.yaml").read_text("utf-8"))
    paths = resolve_model_paths(manifest, "Qwen-Image2.1-Q8", models_root)
    main_file = paths["qi21-dit-q8"]

    missing = check_model_files(manifest, "Qwen-Image2.1-Q8", models_root)
    if missing:
        raise RuntimeError(f"模型文件缺失：{missing}")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 与平台 ModelFileChecker 一致：声明 size_bytes 时容忍 1% 误差
_SIZE_TOLERANCE = 0.99


# ---------------------------------------------------------------------------
# manifest 结构访问
# ---------------------------------------------------------------------------


def _models_block(manifest: dict) -> dict:
    """取出 ``manifest.models`` 块（缺失 / 类型错误抛 ``ValueError``）。"""
    if not isinstance(manifest, dict):
        raise ValueError("manifest 必须是 dict（yaml.safe_load 的结果）")
    models = manifest.get("models")
    if not isinstance(models, dict):
        raise ValueError("manifest.models 缺失或不是 dict")
    return models


def _variants(manifest: dict) -> list[dict]:
    """manifest 声明的 variants[]（过滤非 dict 项）。"""
    variants = _models_block(manifest).get("variants") or []
    return [v for v in variants if isinstance(v, dict)]


def _alias_matches(alias: Any, key: str) -> bool:
    """alias 支持 str 与 list[str] 两种声明形态（v0.3.8+）。"""
    if isinstance(alias, str):
        return alias == key
    if isinstance(alias, (list, tuple)):
        return key in alias
    return False


def _find_variant(manifest: dict, variant: str) -> dict:
    """按 ``name`` 或 ``alias`` 定位 variant。

    Args:
        manifest: manifest.yaml 解析后的 dict
        variant: variant 的 name 或 alias（空值 / 未知值抛 ``ValueError``）

    Returns:
        matches 的 variant dict（manifest 原始结构，不做字段补全）
    """
    if not variant or not str(variant).strip():
        raise ValueError("variant 不能为空（需传 variant.name 或 alias）")
    key = str(variant).strip()

    variants = _variants(manifest)
    for v in variants:
        if v.get("name") == key:
            return v
    for v in variants:
        if _alias_matches(v.get("alias"), key):
            return v

    declared = [v.get("name") for v in variants]
    raise ValueError(f"未知 variant {key!r}（manifest 声明：{declared}）")


def _file_index(manifest: dict) -> dict[str, dict]:
    """``model_files[]`` 的 id → 声明 dict 索引。"""
    files = _models_block(manifest).get("model_files") or []
    index: dict[str, dict] = {}
    for f in files:
        if not isinstance(f, dict):
            continue
        fid = f.get("id")
        if fid:
            index[str(fid)] = f
    return index


# ---------------------------------------------------------------------------
# 单文件就绪判定
# ---------------------------------------------------------------------------


def _file_path(entry: dict, models_root: Path) -> Path:
    """``models_root / target_dir / filename``（filename 可为目录，如 marker）。"""
    target_dir = str(entry.get("target_dir") or "")
    filename = str(entry.get("filename") or "")
    return models_root / target_dir / filename


def _entry_ready(entry: dict, models_root: Path) -> bool:
    """单个 model_files 条目是否就绪（不含 json / optional 跳过规则）。"""
    path = _file_path(entry, models_root)
    if not path.exists():
        return False

    if path.is_dir():
        # 目录型 marker（ltx25 transformer/）：目录非空即视为标志就绪；
        # 非 marker 条目却指向目录 → 声明/落地布局异常，视为未就绪
        if str(entry.get("format") or "").lower() != "marker":
            return False
        try:
            if not any(path.iterdir()):
                return False
        except OSError as exc:  # 权限 / 句柄异常按未就绪处理
            logger.warning("读取目录失败（视为未就绪）: %s, err=%s", path, exc)
            return False
    else:
        try:
            actual_size = path.stat().st_size
        except OSError as exc:
            logger.warning("读取文件大小失败（视为未就绪）: %s, err=%s", path, exc)
            return False
        # 空文件视为下载中断
        if actual_size == 0:
            return False
        # 与平台一致：仅当声明了 size_bytes 才做 1% 容差比对
        expected_size = int(entry.get("size_bytes") or 0)
        if expected_size > 0 and actual_size < expected_size * _SIZE_TOLERANCE:
            return False

    # marker 整仓就绪性：标志文件存在 ≠ 关键权重齐全
    if str(entry.get("format") or "").lower() == "marker":
        target_dir_abs = models_root / str(entry.get("target_dir") or "")
        for key_file in entry.get("key_files") or []:
            if not (target_dir_abs / key_file).exists():
                logger.debug(
                    "marker 关键权重缺失: id=%s, key_file=%s", entry.get("id"), key_file
                )
                return False

    return True


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def resolve_model_paths(
    manifest: dict,
    variant: str,
    models_root: Path | str,
) -> dict[str, Path]:
    """解析 variant 的模型绝对路径。

    Args:
        manifest: manifest.yaml 解析后的 dict
        variant: variant 的 name 或 alias
        models_root: 模型根目录（如 ``models/``）

    Returns:
        dict[str, Path]：
            - ``{variant_name: models_root / variants[].path}``：variant 主路径
              （文件或目录，manifest 已声明 path 时恒存在）
            - ``{file_id: models_root / target_dir / filename}``：该 variant 关联的
              每个 ``model_file_ids`` 文件；未声明 ids 时仅返回 variant_name 一项

    Raises:
        ValueError: manifest 缺 models 块 / variant 为空或未知 /
            引用了未声明的 model_file id
    """
    v = _find_variant(manifest, variant)
    root = Path(models_root)
    index = _file_index(manifest)

    result: dict[str, Path] = {}
    name = str(v.get("name") or "")
    declared_path = v.get("path")
    if declared_path:
        result[name] = root / str(declared_path)

    for file_id in v.get("model_file_ids") or []:
        entry = index.get(str(file_id))
        if entry is None:
            raise ValueError(
                f"variant {name!r} 引用了未声明的 model_file id {file_id!r}"
            )
        # file_id 优先于 variant_name（同名时以文件路径为准）
        result[str(file_id)] = _file_path(entry, root)

    return result


def check_model_files(
    manifest: dict,
    variant: str,
    models_root: Path | str,
) -> list[str]:
    """检查 variant 关联的模型文件，返回缺失的 ``model_file_ids``。

    口径与平台 ``ModelFileChecker.check_variants()`` 的 ``missing_file_ids`` 一致：
        - ``format: json`` 的配置文件、``optional: true`` 的可选组件不参与判定
        - marker 标志文件需 ``key_files`` 全存在
        - 声明了 ``size_bytes`` 的文件按 1% 容差比对
        - variant 引用了未声明的 id → 计为缺失

    Args:
        manifest: manifest.yaml 解析后的 dict
        variant: variant 的 name 或 alias
        models_root: 模型根目录（如 ``models/``）

    Returns:
        缺失的 file id 列表（保持 ``model_file_ids`` 声明顺序）；
        variant 未声明 ``model_file_ids`` 时返回空列表

    Raises:
        ValueError: manifest 缺 models 块 / variant 为空或未知
    """
    v = _find_variant(manifest, variant)
    file_ids = [str(i) for i in (v.get("model_file_ids") or [])]
    if not file_ids:
        return []

    root = Path(models_root)
    index = _file_index(manifest)

    missing: list[str] = []
    for file_id in file_ids:
        entry = index.get(file_id)
        if entry is None:
            # manifest 引用悬空：平台侧同样计为缺失
            missing.append(file_id)
            continue
        if str(entry.get("format") or "").lower() == "json":
            continue
        if entry.get("optional"):
            continue
        if not _entry_ready(entry, root):
            missing.append(file_id)
    return missing
