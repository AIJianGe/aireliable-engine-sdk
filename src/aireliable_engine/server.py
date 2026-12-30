"""引擎 HTTP 服务骨架（任务 71 P0-C：13 份 ``server.py`` 的公共部分下沉）。

每个引擎原本各自抄写一套「FastAPI 创建 + lifespan + CORS + 8 标准端点 +
日志级别端点 + 静态挂载 + 根路径重定向」，差异只在：

    - 引擎标识 / title / description / version
    - 额外路由（``/upload`` / ``/voices`` / ``/schemes`` / 反向代理 catch-all ...）
    - 静态目录（``/ui`` / ``/output`` ...）
    - 根路径跳转目标（多数引擎是 ``/ui/``，无 WebUI 的引擎可不跳转）
    - 启动/关闭钩子（异步 variant 扫描、子进程回收 ...）

本模块把这 7 类差异做成参数，其余全部内置。

用法::

    from aireliable_engine.server import build_engine_app, run_engine_server
    from .config import EngineConfig, parse_args
    from .engine import XxxEngine

    def main() -> None:
        config = parse_args()
        app = build_engine_app(
            XxxEngine,
            config=config,
            title="Xxx Engine",
            static_dirs={"/ui": Path(__file__).parent / "webui",
                         "/output": config.output_root},
            extra_routers=[upload_router],
        )
        run_engine_server(app, config=config)

注意（任务 71 T3.1）：SDK ``remote_routes.py`` 已有 ``create_engine_app``
（远程引擎 app 工厂），本模块的工厂因此命名 ``build_engine_app``。

路由注册顺序（后注册的路由不会覆盖先注册的同路径路由）：

    1. 8 个标准端点 + 异常处理器
    2. 根路径 307 重定向（``redirect_root``）
    3. ``/log_level``（``register_log_level_endpoint``）
    4. 静态目录挂载（``static_dirs``）
    5. ``extra_routers``（**最后**，便于 catch-all 反向代理正常工作）

引擎内部访问实例：``app.state.engine`` / ``app.state.config``，或
``get_engine(app)`` / ``get_config(app)``。
"""

from __future__ import annotations

import argparse
import inspect
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

from fastapi import APIRouter, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from .engine_base import BaseEngine
from .logging_config import register_log_level_endpoint, setup_engine_logging
from .model_inventory import (
    build_model_inventory,
    empty_inventory,
    load_manifest_models,
    resolve_manifest_path,
)
from .schemas import (
    ErrorResponse,
    HealthResponse,
    InferRequest,
    LoadRequest,
    LoraLoadRequest,
    LoraUnloadRequest,
)
from .state_machine import RuntimeState

logger = logging.getLogger(__name__)

EngineFactory = Callable[[Any], BaseEngine]
Hook = Callable[[BaseEngine], Union[None, Awaitable[None]]]
PathLike = Union[str, Path]


# ===== 应用内实例访问 =====

def get_engine(app: FastAPI) -> BaseEngine:
    """获取 app 上绑定的引擎实例（lifespan 之前调用会抛错）。"""
    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise RuntimeError("引擎未初始化（FastAPI lifespan 未执行？）")
    return engine


def get_config(app: FastAPI) -> Any:
    """获取 app 上绑定的引擎配置。"""
    config = getattr(app.state, "config", None)
    if config is None:
        raise RuntimeError("配置未初始化")
    return config


# ===== 配置解析 =====

def _load_config(
    config_cls: Optional[type] = None,
    config_loader: Optional[Callable[[], Any]] = None,
) -> Any:
    """按 ``config_loader`` → ``config_cls.parse_args()`` → ``config_cls()`` 解析配置。"""
    if config_loader is not None:
        return config_loader()
    if config_cls is None:
        raise ValueError("build_engine_app：config / config_cls / config_loader 至少提供一个")
    parse = getattr(config_cls, "parse_args", None)
    if callable(parse):
        return parse()
    return config_cls()


# ===== 应用工厂 =====

def build_engine_app(
    engine_factory: EngineFactory,
    *,
    config: Any = None,
    config_cls: Optional[type] = None,
    config_loader: Optional[Callable[[], Any]] = None,
    title: str = "AIReliable Engine",
    description: str = "",
    version: str = "0.1.0",
    extra_routers: Optional[Sequence[APIRouter]] = None,
    static_dirs: Optional[Mapping[str, PathLike]] = None,
    cors: bool = True,
    redirect_root: Optional[str] = "/ui/",
    infer_request_cls: Optional[type] = None,
    skip_endpoints: Optional[Sequence[str]] = None,
    manifest_path: Optional[PathLike] = None,
    startup_hook: Optional[Hook] = None,
    shutdown_hook: Optional[Hook] = None,
) -> FastAPI:
    """创建引擎 FastAPI 应用（lifespan + CORS + 8 端点 + 静态 + 重定向）。

    Args:
        engine_factory: ``config -> BaseEngine`` 的构造器
        config: 已解析的配置；为 None 时用 ``config_loader`` / ``config_cls`` 解析
        config_cls: 配置类（优先调用其 ``parse_args()``，否则无参构造）
        config_loader: 自定义配置解析函数（优先级最高）
        title / description / version: OpenAPI 元信息
        extra_routers: 额外路由（在标准端点与静态挂载之后注册）
        static_dirs: 静态目录映射 ``{挂载前缀: 目录}``；目录不存在时自动创建，
            包含 ``index.html`` 时按 ``html=True`` 挂载
        cors: 是否加 ``allow_origins=["*"]`` 的 CORS 中间件
        redirect_root: 根路径 ``/`` 的 307 跳转目标；None 表示不注册
        infer_request_cls: ``/infer`` 请求体模型；引擎有强类型 ``Inputs`` 时传入
            自己的 ``InferRequest``（默认 SDK 通用模型，``inputs`` 为 dict）
        skip_endpoints: 不注册的标准端点路径（如 ``["/load"]``）；引擎需通过
            ``extra_routers`` 自行实现，用于标准端点行为无法满足的场景。
            v0.5.0+ 也可传 ``"/models"`` 跳过内置模型清单端点
        manifest_path: 引擎 ``manifest.yaml`` 路径；None 时按引擎类模块所在目录自动定位
            （``GET /models`` 读取其 ``models`` 块，与平台「模型管理」同口径）
        startup_hook: lifespan 启动钩子（引擎实例化之后、yield 之前）
        shutdown_hook: lifespan 关闭钩子；None 时按状态机自动卸载已加载模型

    Returns:
        FastAPI: 配置好的应用实例
    """
    if config is None:
        config = _load_config(config_cls, config_loader)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """启动：日志初始化 → 引擎构造 → 钩子；关闭：钩子 / 自动卸载。"""
        app.state.config = config
        setup_engine_logging(
            engine_id=getattr(config, "engine_id", ""),
            log_level=getattr(config, "log_level", "INFO"),
            log_dir=getattr(config, "log_dir", None),
        )

        logger.info("===== %s 启动 =====", title)
        logger.info(
            "配置: %s",
            config.to_dict() if hasattr(config, "to_dict") else vars(config),
        )

        engine = engine_factory(config)
        app.state.engine = engine
        # 模型清单数据源：显式路径优先，否则按引擎模块目录定位 manifest.yaml
        app.state.manifest_path = resolve_manifest_path(engine, manifest_path)
        if startup_hook is not None:
            result = startup_hook(engine)
            if result is not None:
                await result
        logger.info(
            "引擎实例化完成: state=%s",
            getattr(getattr(engine, "state_machine", None), "state", "unknown"),
        )

        yield

        logger.info("===== %s 关闭 =====", title)
        try:
            if shutdown_hook is not None:
                result = shutdown_hook(engine)
                if result is not None:
                    await result
            elif _is_model_loaded(engine):
                await engine.unload()
                logger.info("关闭时卸载模型成功")
        except Exception as e:  # 关闭失败不影响进程退出
            logger.warning("关闭时清理资源失败: %s", e)
        finally:
            app.state.engine = None

    app = FastAPI(
        title=title,
        description=description,
        version=version,
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.engine_factory = engine_factory
    app.state.manifest_path = resolve_manifest_path(None, manifest_path)

    if cors:
        # v0.1 简化，生产环境应限制（与 13 个引擎现状一致）
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    skip = set(skip_endpoints or ())
    _register_standard_endpoints(
        app,
        infer_request_cls=infer_request_cls,
        skip=skip,
    )
    # v0.5.0+：模型清单端点 + 共享前端组件（与平台「模型管理」同口径）
    _register_model_inventory_endpoints(app, skip=skip)

    if redirect_root:
        target = redirect_root if redirect_root.endswith("/") else f"{redirect_root}/"

        @app.get("/", include_in_schema=False)
        async def _root_redirect() -> RedirectResponse:
            return RedirectResponse(url=target, status_code=307)

    register_log_level_endpoint(app)

    for prefix, directory in (static_dirs or {}).items():
        _mount_static(app, prefix, Path(directory))

    for router in extra_routers or []:
        app.include_router(router)

    return app


def _is_model_loaded(engine: BaseEngine) -> bool:
    """模型是否在显存 / 子进程是否运行（用于关闭时自动卸载）。"""
    sm = getattr(engine, "state_machine", None)
    state = getattr(sm, "state", None)
    return state in (RuntimeState.READY, RuntimeState.INFERRING)


def _mount_static(app: FastAPI, prefix: str, directory: Path) -> None:
    """挂载静态目录；目录缺失时自动创建。"""
    directory.mkdir(parents=True, exist_ok=True)
    mount_path = "/" + prefix.strip("/")
    name = mount_path.strip("/").replace("/", "_") or "static"
    app.mount(
        mount_path,
        StaticFiles(
            directory=str(directory),
            html=(directory / "index.html").exists(),
        ),
        name=name,
    )
    logger.info("静态目录挂载: %s -> %s", mount_path, directory)


# ===== 上传目录 =====

# 上传目录：固定路径，或返回路径的零参函数（配置文件在 import 后才解析时使用）
UploadTarget = Union[str, Path, Callable[[], Union[str, Path]]]


def mount_upload(
    router: APIRouter,
    target_dir: UploadTarget,
    *,
    default_filename: str = "upload.bin",
    log_label: str = "文件",
    url_prefix: Optional[str] = None,
) -> None:
    """在 ``router`` 上注册 ``POST /upload``（multipart 文件落盘，返回引擎侧路径）。

    行为与 13 引擎原实现一致：文件名只取 basename（防路径穿越）+ 8 位 uuid 前缀
    （防重名覆盖），1MB 分块写盘，返回 ``{"path", "filename", "size"}``。
    ``url_prefix`` 非空时额外返回 ``url``（静态挂载可直接播放，如 VSR 的 ``/output``）。

    Args:
        router: 引擎的 ``APIRouter``（通常作为 ``extra_routers`` 传入骨架）
        target_dir: 落盘目录；传零参函数时在**请求时**解析（引擎 import 早于配置解析）
        default_filename: 上传未带文件名时的兜底名
        log_label: 日志前缀（如 ``视频`` / ``参考音频``）
        url_prefix: 静态挂载前缀（如 ``/output``），非空时返回值追加 ``url``
    """

    @router.post("/upload")
    async def upload(file: UploadFile) -> dict[str, Any]:
        """接收 multipart 文件并落盘，返回引擎侧绝对路径。"""
        directory = Path(target_dir() if callable(target_dir) else target_dir)
        directory.mkdir(parents=True, exist_ok=True)

        safe_name = Path(file.filename or default_filename).name
        dest = directory / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        size = 0
        try:
            with open(dest, "wb") as handle:
                while True:
                    chunk = await file.read(1024 * 1024)  # 1MB 分块
                    if not chunk:
                        break
                    handle.write(chunk)
                    size += len(chunk)
        finally:
            await file.close()

        logger.info("%s上传: %s (%d bytes) -> %s", log_label, safe_name, size, dest)
        result: dict[str, Any] = {
            "path": str(dest),
            "filename": safe_name,
            "size": size,
        }
        if url_prefix:
            result["url"] = f"{url_prefix.rstrip('/')}/{dest.name}"
        return result


# ===== 8 个标准端点 =====

def _register_standard_endpoints(
    app: FastAPI,
    *,
    infer_request_cls: Optional[type] = None,
    skip: Optional[set[str]] = None,
) -> None:
    """注册 8 个标准端点（实现委托 ``BaseEngine``，禁止二次实现业务逻辑）。

    ``skip`` 中的路径不注册（引擎通过 ``extra_routers`` 自行实现），用于
    标准端点行为无法覆盖的场景（如 minimax_h3_video 的 ``/load`` 需读原始 body）。
    """
    skip = skip or set()
    body_cls = infer_request_cls or InferRequest

    if "/health" not in skip:

        @app.get("/health", response_model=HealthResponse)
        async def health() -> HealthResponse:
            """健康检查。"""
            return await get_engine(app).health()

    if "/capabilities" not in skip:

        @app.get("/capabilities")
        async def capabilities() -> dict:
            """能力声明。

            variants 逐项 ``model_dump()`` 序列化，保留子类扩展字段
            （如 llama_cpp 的 path / mmproj / alias）。引擎定义了
            ``capabilities_extra()`` 时合并其返回值（如 qwen_image_21 的三模式声明）。
            """
            engine = get_engine(app)
            resp = await engine.capabilities()
            data = resp.model_dump()
            variants = getattr(resp, "variants", None)
            if variants is not None:
                data["variants"] = [v.model_dump() for v in variants]
            extra = getattr(engine, "capabilities_extra", None)
            if callable(extra):
                data.update(extra())
            # v0.5.0+：用 manifest 口径覆盖档位可用性/缺失文件，保证引擎 WebUI
            # 下拉的「可用 / 不可用」与平台「引擎详情 → 模型管理」完全一致
            return _merge_inventory_variants(
                data, await _get_model_inventory(app)
            )

    if "/load" not in skip:

        @app.post("/load")
        async def load(request: LoadRequest) -> dict:
            """加载模型权重。"""
            try:
                response = await get_engine(app).load(request)
                return response.model_dump()
            except FileNotFoundError as e:
                raise HTTPException(status_code=404, detail=str(e))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                logger.exception("加载失败")
                raise HTTPException(status_code=500, detail=str(e))

    if "/unload" not in skip:

        @app.post("/unload")
        async def unload() -> dict:
            """卸载模型（释放显存 / 停止子进程）。"""
            try:
                response = await get_engine(app).unload()
                return response.model_dump()
            except Exception as e:
                logger.exception("卸载失败")
                raise HTTPException(status_code=500, detail=str(e))

    if "/infer" not in skip:

        async def infer(request):
            """推理（SSE 流式返回进度与结果）。"""
            return StreamingResponse(
                get_engine(app).infer(request),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",  # Nginx 不缓冲
                },
            )

        # 动态注入请求体类型：引擎可用自己的强类型 InferRequest（如 llama_cpp）。
        # 不能在函数注解里直接写局部变量（本模块使用 from __future__ import annotations，
        # 注解是字符串，FastAPI 在模块全局解析时找不到局部名）。
        infer.__annotations__ = {"request": body_cls}
        app.add_api_route("/infer", infer, methods=["POST"], name="infer")

    if "/status" not in skip:

        @app.get("/status")
        async def status() -> dict:
            """引擎状态查询。"""
            return (await get_engine(app).status()).model_dump()

    if "/lora/load" not in skip:

        @app.post("/lora/load")
        async def lora_load(request: LoraLoadRequest) -> dict:
            """加载 LoRA（不支持时由引擎返回 501）。"""
            try:
                response = await get_engine(app).load_lora(request)
                return response.model_dump()
            except HTTPException:
                raise
            except FileNotFoundError as e:
                raise HTTPException(status_code=404, detail=str(e))
            except Exception as e:
                logger.exception("LoRA 加载失败")
                raise HTTPException(status_code=500, detail=str(e))

    if "/lora/unload" not in skip:

        @app.post("/lora/unload")
        async def lora_unload(request: LoraUnloadRequest) -> dict:
            """卸载 LoRA（不支持时由引擎返回 501）。"""
            try:
                response = await get_engine(app).unload_lora(request)
                return response.model_dump()
            except HTTPException:
                raise
            except Exception as e:
                logger.exception("LoRA 卸载失败")
                raise HTTPException(status_code=500, detail=str(e))

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        """HTTP 异常统一格式（与 13 个引擎现状一致）。"""
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error={
                "type": exc.__class__.__name__,
                "message": str(exc.detail),
                "code": exc.status_code,
            }).model_dump(),
        )


# ===== 模型清单（v0.5.0+）=====

# 文件系统状态可能随下载变化，缓存 5 秒避免 WebUI 每次轮询都全量扫描模型目录
_INVENTORY_TTL_SECONDS = 5.0
_SDK_WEBUI_DIR = Path(__file__).parent / "webui"


async def _get_model_inventory(app: FastAPI, *, force: bool = False) -> Optional[dict]:
    """构建 / 读取模型清单（引擎可覆写 ``engine.model_inventory()``）。"""
    cache = getattr(app.state, "_inventory_cache", None)
    now = time.monotonic()
    if (
        not force
        and cache is not None
        and now - cache.get("ts", 0.0) < _INVENTORY_TTL_SECONDS
    ):
        return cache.get("data")

    engine = getattr(app.state, "engine", None)
    if engine is None:
        return None

    data: Optional[dict] = None
    hook = getattr(engine, "model_inventory", None)
    if callable(hook):
        result = hook()
        if inspect.isawaitable(result):
            result = await result
        if result:
            data = result

    if data is None:
        config = getattr(app.state, "config", None)
        manifest = getattr(app.state, "manifest_path", None)
        models_root = Path(getattr(config, "models_root", "models") or "models")
        engine_id = getattr(config, "engine_id", "") or ""
        engine_name = getattr(config, "engine_name", "") or ""
        models = load_manifest_models(manifest)
        if models:
            data = build_model_inventory(
                models,
                models_root,
                engine_id=engine_id,
                engine_name=engine_name,
                manifest_path=manifest,
            )
        else:
            data = empty_inventory(
                engine_id=engine_id,
                engine_name=engine_name,
                models_root=models_root,
                manifest_path=manifest,
                message=(
                    "manifest.yaml 未声明 models 块，无法展示模型清单"
                    if manifest
                    else "未找到 manifest.yaml，无法读取模型清单"
                ),
            )

    app.state._inventory_cache = {"ts": now, "data": data}
    return data


def _merge_inventory_variants(data: dict, inventory: Optional[dict]) -> dict:
    """用清单口径覆盖 /capabilities 的档位字段（平台详情为准）。"""
    if not inventory:
        return data
    by_name = {
        v.get("name"): v for v in (inventory.get("variants") or []) if v.get("name")
    }
    if not by_name:
        return data
    for variant in data.get("variants") or []:
        if not isinstance(variant, dict):
            continue
        info = by_name.get(variant.get("name"))
        if not info:
            continue
        variant["available"] = bool(info.get("available"))
        variant["model_file_ids"] = info.get("model_file_ids") or []
        variant["missing_file_ids"] = info.get("missing_file_ids") or []
        alias = info.get("alias_text") or info.get("alias")
        if alias:
            variant["alias"] = alias
        for key in ("base_model", "precision", "loader", "vram_required"):
            if info.get(key):
                variant[key] = info[key]
    return data


def _register_model_inventory_endpoints(app: FastAPI, *, skip: set[str]) -> None:
    """注册 ``GET /models`` 与共享前端组件 ``GET /sdk/model-inventory.js``。"""
    if "/models" not in skip:

        @app.get("/models", include_in_schema=False)
        async def model_inventory(refresh: int = 0) -> dict:
            """模型清单（字段名与平台 ModelFileChecker / VariantStatus 一致）。"""
            data = await _get_model_inventory(app, force=bool(refresh))
            if data is None:
                raise HTTPException(status_code=503, detail="引擎未初始化")
            return data

    component = _SDK_WEBUI_DIR / "model-inventory.js"

    @app.get("/sdk/model-inventory.js", include_in_schema=False)
    async def sdk_model_inventory_js() -> FileResponse:
        """共享模型清单组件（各引擎 WebUI 用同一个脚本，避免复制粘贴）。"""
        if not component.exists():
            raise HTTPException(status_code=404, detail="共享组件缺失")
        return FileResponse(
            str(component),
            media_type="application/javascript",
            headers={"Cache-Control": "no-cache"},
        )


# ===== 启动器 =====

def parse_server_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """解析通用启动参数（``--host`` / ``--port`` / ``--log-level``）。

    使用 ``parse_known_args``，允许引擎有自己的额外参数。
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", dest="log_level", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def run_engine_server(
    app: Optional[FastAPI] = None,
    argv: Optional[Sequence[str]] = None,
    *,
    config: Any = None,
    factory: Optional[Callable[[Any], FastAPI]] = None,
    config_cls: Optional[type] = None,
    config_loader: Optional[Callable[[], Any]] = None,
) -> None:
    """用 uvicorn 启动引擎服务。

    Args:
        app: 已创建的应用；为 None 时用 ``factory(config)`` 现场创建
        argv: 命令行参数（默认 ``sys.argv[1:]``），支持 ``--host/--port/--log-level``
        config: 已解析配置（提供 host / port / log_level 默认值）
        factory: ``config -> FastAPI`` 构造器（``app`` 为 None 时必需）
        config_cls / config_loader: ``config`` 为 None 时的配置解析入口
    """
    opts = parse_server_args(argv)
    if config is None:
        config = _load_config(config_cls, config_loader)

    if app is None:
        if factory is None:
            raise ValueError("run_engine_server：app 与 factory 至少提供一个")
        app = factory(config)

    host = opts.host or getattr(config, "host", "127.0.0.1")
    port = opts.port or getattr(config, "port", 8000)
    log_level = (opts.log_level or getattr(config, "log_level", "INFO")).lower()

    import uvicorn

    logger.info("启动服务: host=%s, port=%s, log_level=%s", host, port, log_level)
    uvicorn.run(app, host=host, port=port, log_level=log_level)
