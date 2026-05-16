"""Optional: Starlette HTTP server."""

from __future__ import annotations

import time

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ._core import SandboxConfig, SandboxPool, _TOOL_SCHEMAS


class SandboxServer:
    def __init__(self, pool_size: int = 4, config: SandboxConfig | None = None,
                 api_key: str | None = None):
        self._pool = SandboxPool(pool_size, config)
        self._key = api_key
        self._t0 = time.time()
        self.app = Starlette(routes=[
            Route("/health", self._health),
            Route("/tools", self._tools),
            Route("/execute", self._execute, methods=["POST"]),
        ], on_startup=[self._pool.start], on_shutdown=[self._pool.stop])

    def _auth(self, r: Request) -> JSONResponse | None:
        if self._key and r.headers.get("authorization") != f"Bearer {self._key}":
            return JSONResponse({"error": "unauthorized"}, 401)
        return None

    async def _health(self, r: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "uptime": round(time.time() - self._t0, 1)})

    async def _tools(self, r: Request) -> JSONResponse:
        if e := self._auth(r): return e
        return JSONResponse([{"type": "function", "function": s} for s in _TOOL_SCHEMAS.values()])

    async def _execute(self, r: Request) -> JSONResponse:
        if e := self._auth(r): return e
        body = await r.json()
        name = body.get("tool_name")
        if not name:
            return JSONResponse({"error": "tool_name required"}, 400)
        result = await self._pool.exec_tool(name, **body.get("parameters", {}))
        return JSONResponse({"name": result.name, "success": result.success,
                             "output": result.output, "error": result.error})

    def run(self, host: str = "0.0.0.0", port: int = 8000):
        import uvicorn
        uvicorn.run(self.app, host=host, port=port)
