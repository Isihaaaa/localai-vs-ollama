"""``harness watch``: the Run monitor's web view.

One dependency-free HTML/JS page (``static/index.html``) with uPlot vendored next to it, kept
up to date over Server-Sent Events. Nothing is loaded from the internet. The server only reads
the sessions' contract files through ``SessionStore``; it never talks to the harness.

By default it binds to ``127.0.0.1``. With ``--lan`` it listens on every interface and every
request must carry the one-time access key (``?key=…``) printed with the address.
"""

import asyncio
import json
import secrets
import socket
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio.to_thread
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from harness.monitor.sessions import SessionStore

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_PORT = 8765
LOCALHOST = "127.0.0.1"
ALL_INTERFACES = "0.0.0.0"
KEEPALIVE_SECONDS = 15.0


class _RequireKey:
    """Refuses every request without the access key, as ``?key=`` or the cookie the page gets."""

    def __init__(self, app: ASGIApp, key: str) -> None:
        self.app = app
        self.key = key

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            request = Request(scope)
            given = request.query_params.get("key") or request.cookies.get("monitor_key") or ""
            if not secrets.compare_digest(given.encode(), self.key.encode()):
                await PlainTextResponse("Access key required.", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(store: SessionStore, *, access_key: str | None = None, poll_seconds: float = 1.0) -> ASGIApp:
    async def read(call: Callable[[], Any]) -> Any:
        return await anyio.to_thread.run_sync(call)

    async def index(request: Request) -> Response:
        response = FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})
        if access_key:
            response.set_cookie("monitor_key", access_key, httponly=True, samesite="strict")
        return response

    async def sessions(request: Request) -> Response:
        return JSONResponse(await read(store.summaries))

    async def session(request: Request) -> Response:
        detail = await read(lambda: store.detail(request.path_params["session_id"]))
        return JSONResponse(detail) if detail is not None else JSONResponse({"error": "no such session"}, 404)

    def stream(snapshot: Callable[[Request], Callable[[], Any]]) -> Callable[[Request], Awaitable[Response]]:
        async def endpoint(request: Request) -> Response:
            return StreamingResponse(
                _events(request, snapshot(request), poll_seconds),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )

        return endpoint

    async def _events(request: Request, snapshot: Callable[[], Any], interval: float) -> AsyncIterator[str]:
        last, quiet = None, 0.0
        while not await request.is_disconnected():
            data = json.dumps(await read(snapshot), ensure_ascii=False)
            if data != last:
                last, quiet = data, 0.0
                yield f"data: {data}\n\n"
            elif quiet >= KEEPALIVE_SECONDS:
                quiet = 0.0
                yield ": keepalive\n\n"
            await asyncio.sleep(interval)
            quiet += interval

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/api/sessions", sessions),
            Route("/api/sessions/{session_id}", session),
            Route("/stream/sessions", stream(lambda request: store.summaries)),
            Route(
                "/stream/sessions/{session_id}",
                stream(lambda request: lambda: store.detail(request.path_params["session_id"])),
            ),
            Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
        ]
    )
    return _RequireKey(app, access_key) if access_key else app


def lan_address() -> str:
    """This machine's address on the local network, without sending anything."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            return str(probe.getsockname()[0])
        except OSError:
            return socket.gethostbyname(socket.gethostname())


def print_qr(url: str) -> None:
    import qrcode  # type: ignore[import-untyped]

    code = qrcode.QRCode(border=1)
    code.add_data(url)
    try:
        code.print_ascii(out=sys.stdout, invert=True)
    except UnicodeEncodeError:
        print("(This terminal cannot show the QR code; type the address on the phone instead.)")


def serve(store: SessionStore, *, port: int = DEFAULT_PORT, lan: bool = False) -> None:
    import uvicorn

    key = secrets.token_urlsafe(16) if lan else None
    app = create_app(store, access_key=key)
    if lan:
        url = f"http://{lan_address()}:{port}/?key={key}"
        print(f"Run monitor on the local network: {url}")
        print("Anyone with this address can read the monitor until it stops. Scan it with a phone:")
        print_qr(url)
    else:
        print(f"Run monitor: http://{LOCALHOST}:{port}/  (only this machine; --lan opens it to the network)")
    print("Read-only: stopping it with Ctrl+C never affects a run.")
    uvicorn.run(
        app,
        host=ALL_INTERFACES if lan else LOCALHOST,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=1,
    )
