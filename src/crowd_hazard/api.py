from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Path as ParameterPath, Query, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.websockets import WebSocketDisconnect

from .alerts import Level
from .config import AppConfig, Source, Thresholds, Zone, load_config
from .physics import homography
from .service import Monitor

ASSETS = Path(__file__).with_name("web")
Severity = Literal["ELEVATED", "WARNING", "CRITICAL"]


def same_origin(origin: str | None, host: str) -> bool:
    if not origin:
        return True
    try:
        url = urlsplit(origin)
        return url.scheme in {"http", "https"} and url.netloc.lower() == host.lower()
    except ValueError:
        return False


def create_app(config_path: Path, *, initial: AppConfig | None = None,
               public_demo: bool | None = None, autostart: bool = True) -> FastAPI:
    config_path = config_path.resolve()
    public = bool(os.getenv("RENDER") or os.getenv("CROWD_PUBLIC_DEMO") == "1") if public_demo is None else public_demo
    config = initial or load_config(config_path)
    if public and config.source.mode != "demo":
        raise ValueError("Hosted demo mode requires a synthetic source")
    if public:
        config = config.model_copy(deep=True)
        config.capture.max_fps = min(config.capture.max_fps, 12)
    monitor = Monitor(config)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if autostart:
            await asyncio.to_thread(monitor.start, config)
        try:
            yield
        finally:
            await asyncio.to_thread(monitor.close)

    app = FastAPI(title="Crowd Hazard Monitor", version="0.1.0", lifespan=lifespan)
    app.state.monitor = monitor
    if not public:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(ASSETS / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz", include_in_schema=False)
    def ready() -> JSONResponse:
        state = monitor.metrics()["status"]
        return JSONResponse({"status": state}, status_code=503 if state == "error" else 200)

    @app.get("/api/health")
    @app.get("/api/metrics")
    def health() -> dict:
        return monitor.metrics()

    @app.get("/api/config")
    def settings() -> dict:
        current = monitor.config
        source = current.source.model_dump(exclude={"path"})
        return {"source": source, "thresholds": current.forecast.thresholds,
                "calibrated": current.calibration is not None, "public_demo": public,
                "horizons_s": current.forecast.horizons_s}

    @app.get("/api/zones")
    def zones() -> list[Zone]:
        return monitor.config.zones

    @app.get("/api/events")
    def events(limit: Annotated[int, Query(ge=1, le=250)] = 100,
               level: Severity | None = None,
               zone: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,32}$")] = None) -> list[dict]:
        return monitor.store.list(limit, Level[level] if level else None, zone)

    @app.get("/api/events/{event_id}/snapshot", response_class=FileResponse)
    def snapshot(event_id: Annotated[str, ParameterPath(pattern=r"^[a-f0-9]{32}$")]) -> FileResponse:
        path = monitor.store.snapshot(event_id)
        if path is None:
            raise HTTPException(404, "Snapshot unavailable")
        return FileResponse(path, media_type="image/jpeg")

    @app.middleware("http")
    async def restrict_mutations(request: Request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if public:
                return JSONResponse({"detail": "Controls are available in the local app"}, status_code=403)
            if not same_origin(request.headers.get("origin"), request.headers.get("host", "")):
                return JSONResponse({"detail": "Origin does not match this dashboard"}, status_code=403)
        return await call_next(request)

    def switch(update: Callable[[AppConfig], AppConfig]) -> dict:
        try:
            monitor.change(update)
        except (OSError, ValueError) as error:
            raise HTTPException(422, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return monitor.metrics()

    @app.put("/api/source")
    def set_source(source: Source) -> dict:
        return switch(lambda current: current.model_copy(update={"source": source}))

    @app.put("/api/thresholds")
    def set_thresholds(thresholds: Thresholds) -> dict:
        def update(current: AppConfig) -> AppConfig:
            forecast = current.forecast.model_copy(update={"thresholds": thresholds})
            return current.model_copy(update={"forecast": forecast})

        return switch(update)

    @app.post("/api/config/reload")
    def reload_settings() -> dict:
        try:
            updated = load_config(config_path)
            homography(updated.calibration)
        except (OSError, ValueError) as error:
            raise HTTPException(422, "Unable to read the server configuration") from error
        return switch(lambda _: updated)

    @app.get("/video.mjpg", include_in_schema=False)
    async def mjpeg(request: Request) -> StreamingResponse:
        async def chunks():
            previous = None
            while not await request.is_disconnected():
                live = monitor.latest
                if live:
                    generation, result = live
                    key = generation, result.payload["seq"]
                    if key != previous:
                        previous = key
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + result.jpeg + b"\r\n"
                await asyncio.sleep(.12)

        return StreamingResponse(chunks(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/live")
    async def websocket(socket: WebSocket) -> None:
        if not same_origin(socket.headers.get("origin"), socket.headers.get("host", "")):
            await socket.close(code=1008)
            return
        await socket.accept()
        prior = None
        try:
            while True:
                health = monitor.metrics()
                live = monitor.latest
                if live:
                    generation, result = live
                    key = generation, result.payload["seq"], health["status"]
                    if key != prior:
                        prior = key
                        await socket.send_json({"type": "frame", "status": health,
                                                "data": result.payload})
                        await socket.send_bytes(result.jpeg)
                else:
                    key = health["generation"], health["status"]
                    if key != prior:
                        prior = key
                        await socket.send_json({"type": "status", "status": health})
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=.105)
                    if message["type"] == "websocket.disconnect":
                        return
                except TimeoutError:
                    pass
        except (WebSocketDisconnect, OSError):
            return

    return app
