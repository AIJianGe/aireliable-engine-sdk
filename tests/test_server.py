"""任务 71 P0-C：引擎 HTTP 服务骨架单测。

覆盖：
    - 8 标准端点存在性与委托行为
    - lifespan 顺序（构造 → 启动钩子 → 关闭钩子 / 自动卸载）
    - 静态目录挂载（含 ``index.html`` 自动 ``html=True``）
    - CORS 头
    - ``redirect_root`` 307
    - ``extra_routers`` 注册与「catch-all 不吞标准端点」
    - ``--host/--port/--log-level`` 解析
    - ``get_engine`` 在 lifespan 前抛错
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from aireliable_engine import CapabilitiesResponse, VariantInfo
from aireliable_engine.server import (
    build_engine_app,
    get_config,
    get_engine,
    parse_server_args,
)


class FakeConfig:
    """最小引擎配置对象。"""

    def __init__(self, **overrides):
        self.engine_id = "mock"
        self.log_level = "INFO"
        self.log_dir = None
        self.host = "127.0.0.1"
        self.port = 7001
        for key, value in overrides.items():
            setattr(self, key, value)

    def to_dict(self) -> dict:
        return dict(vars(self))


class RichVariant(VariantInfo):
    """带扩展字段的 variant（验证 /capabilities 不丢子类字段）。"""

    path: str = "/models/a.gguf"


def _rich_variant() -> RichVariant:
    return RichVariant(
        name="v1",
        base_model="mock-base",
        precision="bf16",
        loader="gguf",
        vram_required="8GB",
        path="/models/a.gguf",
    )


@pytest.fixture(autouse=True)
def _no_log_dir(monkeypatch):
    """避免测试环境把日志文件写进真实目录。"""
    monkeypatch.delenv("AIRELIABLE_LOG_DIR", raising=False)


def _build(mock_engine, config=None, **kwargs):
    """用共享 mock 引擎构造应用。"""
    config = config or FakeConfig()
    return build_engine_app(lambda _cfg: mock_engine, config=config, **kwargs)


class TestStandardEndpoints:
    """8 个标准端点必须全部可用并委托给引擎。"""

    def test_all_endpoints(self, mock_engine):
        app = _build(mock_engine)
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["engine_id"] == "mock"

            assert client.get("/capabilities").status_code == 200

            load = client.post("/load", json={"variant": "v1"})
            assert load.status_code == 200
            assert load.json()["state"] == "ready"
            assert mock_engine.load_called is True

            assert client.get("/status").status_code == 200

            lora = client.post("/lora/load", json={"name": "l1"})
            assert lora.status_code == 200
            assert mock_engine.load_lora_called is True

            unload_lora = client.post("/lora/unload", json={"name": "l1"})
            assert unload_lora.status_code == 200
            assert mock_engine.unload_lora_called is True

            infer = client.post("/infer", json={"inputs": {}})
            assert infer.status_code == 200
            assert "data:" in infer.text
            assert mock_engine.infer_called is True

            assert client.post("/unload").status_code == 200
            assert client.get("/log_level").status_code == 200

    def test_capabilities_keeps_subclass_fields(self, mock_engine):
        """variants 逐项 model_dump，保留 llama_cpp 类扩展字段。"""

        async def _caps():
            return CapabilitiesResponse(
                engine_id="mock",
                engine_name="Mock",
                capability="chat",
                type="llm",
                variants=[_rich_variant()],
            )

        mock_engine._capabilities_impl = _caps
        app = _build(mock_engine)
        with TestClient(app) as client:
            variants = client.get("/capabilities").json()["variants"]
        assert variants[0]["path"] == "/models/a.gguf"

    def test_get_engine_before_lifespan(self, mock_engine):
        app = _build(mock_engine)
        with pytest.raises(RuntimeError):
            get_engine(app)

    def test_error_mapping(self, mock_engine):
        async def _load_impl(_variant):
            raise FileNotFoundError("模型文件缺失")

        mock_engine._load_impl = _load_impl
        app = _build(mock_engine)
        with TestClient(app) as client:
            resp = client.post("/load", json={})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == 404

    def test_custom_infer_request_cls(self, mock_engine):
        """引擎可覆写 /infer 请求体模型（如 llama_cpp 的强类型 inputs）。"""
        from pydantic import BaseModel

        class CustomInferRequest(BaseModel):
            inputs: dict = {}
            prompt: str

        app = _build(mock_engine, infer_request_cls=CustomInferRequest)
        with TestClient(app) as client:
            assert client.post("/infer", json={"inputs": {}}).status_code == 422
            assert client.post(
                "/infer", json={"inputs": {}, "prompt": "hi"},
            ).status_code == 200

    def test_skip_endpoint(self, mock_engine):
        """skip_endpoints 让引擎自行实现该端点（如 minimax_h3_video 的 /load）。"""
        router = APIRouter()

        @router.post("/load")
        async def custom_load() -> dict:
            return {"custom": True}

        app = _build(mock_engine, skip_endpoints=["/load"], extra_routers=[router])
        with TestClient(app) as client:
            resp = client.post("/load", json={"variant": "v1"})
            assert resp.status_code == 200
            assert resp.json() == {"custom": True}
            assert mock_engine.load_called is False
            # 未跳过的端点照常注册
            assert client.get("/health").status_code == 200

    def test_capabilities_extra(self, mock_engine):
        """引擎自定义 ``capabilities_extra()`` 的字段合并进 /capabilities。"""
        mock_engine.capabilities_extra = lambda: {"modes": ["t2i"], "default_mode": "t2i"}

        app = _build(mock_engine)
        with TestClient(app) as client:
            data = client.get("/capabilities").json()
        assert data["modes"] == ["t2i"]
        assert data["default_mode"] == "t2i"

    def test_lora_load_not_found(self, mock_engine):
        """LoRA 文件缺失 → 404（与 /load 的 FileNotFoundError 口径一致）。"""

        async def _load_lora(_name, _weight):
            raise FileNotFoundError("LoRA 文件缺失")

        mock_engine._load_lora_impl = _load_lora
        app = _build(mock_engine)
        with TestClient(app) as client:
            resp = client.post("/lora/load", json={"name": "l1"})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == 404


class TestLifespan:
    """lifespan 顺序与清理。"""

    def test_hook_order(self, mock_engine):
        calls: list[str] = []
        config = FakeConfig()

        def factory(cfg):
            calls.append("factory")
            return mock_engine

        def startup(engine):
            calls.append("startup")
            assert engine is mock_engine

        async def shutdown(engine):
            calls.append("shutdown")

        app = build_engine_app(
            factory,
            config=config,
            startup_hook=startup,
            shutdown_hook=shutdown,
        )
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert calls == ["factory", "startup"]
            assert get_engine(app) is mock_engine
            assert get_config(app) is config

        assert calls == ["factory", "startup", "shutdown"]
        assert app.state.engine is None

    def test_auto_unload_when_ready(self, mock_engine):
        app = _build(mock_engine)
        with TestClient(app) as client:
            client.post("/load", json={"variant": "v1"})
        assert mock_engine.unload_called is True

    def test_no_unload_when_idle(self, mock_engine):
        app = _build(mock_engine)
        with TestClient(app):
            pass
        assert mock_engine.unload_called is False


class TestRoutes:
    """静态挂载 / 重定向 / CORS / 额外路由。"""

    def test_static_mount_with_index(self, mock_engine, tmp_path: Path):
        webui = tmp_path / "webui"
        webui.mkdir()
        (webui / "index.html").write_text("<h1>ui</h1>", encoding="utf-8")

        app = _build(mock_engine, static_dirs={"/ui": webui})
        with TestClient(app) as client:
            resp = client.get("/ui/")
        assert resp.status_code == 200
        assert "<h1>ui</h1>" in resp.text

    def test_static_mount_creates_missing_dir(self, mock_engine, tmp_path: Path):
        output = tmp_path / "output" / "nested"
        _build(mock_engine, static_dirs={"/output": output})
        assert output.is_dir()

    def test_redirect_root(self, mock_engine):
        app = _build(mock_engine)
        with TestClient(app, follow_redirects=False) as client:
            resp = client.get("/")
        assert resp.status_code == 307
        assert resp.headers["location"] == "/ui/"

    def test_redirect_root_disabled(self, mock_engine):
        app = _build(mock_engine, redirect_root=None)
        with TestClient(app, follow_redirects=False) as client:
            assert client.get("/").status_code == 404

    def test_redirect_root_trailing_slash_normalized(self, mock_engine):
        app = _build(mock_engine, redirect_root="/docs")
        with TestClient(app, follow_redirects=False) as client:
            assert client.get("/").headers["location"] == "/docs/"

    def test_cors_headers(self, mock_engine):
        app = _build(mock_engine)
        with TestClient(app) as client:
            resp = client.get("/health", headers={"Origin": "http://example.com"})
        # allow_credentials=True + allow_origins=["*"] 时 Starlette 回显具体 Origin
        assert resp.headers["access-control-allow-origin"] == "http://example.com"

    def test_cors_disabled(self, mock_engine):
        app = _build(mock_engine, cors=False)
        with TestClient(app) as client:
            resp = client.get("/health", headers={"Origin": "http://example.com"})
        assert "access-control-allow-origin" not in resp.headers

    def test_extra_router_before_catch_all(self, mock_engine):
        """catch-all 反代路由不能吞掉标准端点。"""
        router = APIRouter()

        @router.get("/extra")
        async def extra() -> dict:
            return {"ok": True}

        @router.get("/{path:path}")
        async def proxy(path: str) -> dict:
            return {"proxy": path}

        app = _build(mock_engine, extra_routers=[router])
        with TestClient(app) as client:
            assert client.get("/extra").json() == {"ok": True}
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["engine_id"] == "mock"


class TestParseServerArgs:
    """启动参数解析。"""

    def test_defaults_empty(self):
        args = parse_server_args([])
        assert args.host is None
        assert args.port is None
        assert args.log_level is None

    def test_all_values(self):
        args = parse_server_args(["--host", "0.0.0.0", "--port", "7005", "--log-level", "DEBUG"])
        assert (args.host, args.port, args.log_level) == ("0.0.0.0", 7005, "DEBUG")

    def test_engine_specific_args_ignored(self):
        args = parse_server_args(["--model-dir", "/x", "--port", "8001"])
        assert args.port == 8001
