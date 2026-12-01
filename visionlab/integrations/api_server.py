"""Local HTTP + WebSocket API (FastAPI), bound to 127.0.0.1 only.

Run standalone::

    python -m visionlab.integrations.api_server --weights path/to/best.pt --port 8765

or start/stop it from VisionLab's Integrations page. Endpoints:

=========================  =================================================================================
``GET  /health``           liveness + loaded model + execution backend
``GET  /models``           available pretrained architectures
``POST /load``             JSON ModelSpec ``{"architecture": "yolo26", "weights": "...", "variant": "n"}``
``POST /detect``           image (multipart field ``image`` or raw JPEG/PNG body) -> detections
``POST /track``            same input; stateful per ``session`` query param -> tracks + predictions
``POST /reset``            reset a tracking session
``GET  /groundtruth``      latest frame received from the game ground-truth feed (if running)
``WS   /ws``               send binary JPEG/PNG frames, receive JSON results (lowest overhead)
=========================  =================================================================================
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from dataclasses import asdict
from typing import Any

import cv2
import numpy as np

# Module-level on purpose: with ``from __future__ import annotations`` FastAPI resolves endpoint type hints
# from module globals, so Request/WebSocket must live here (not inside create_app).
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect

log = logging.getLogger(__name__)


class APIState:
    def __init__(self) -> None:
        self.spec: Any = None
        self.adapter: Any = None
        self.sessions: dict[str, Any] = {}
        self.lock = threading.Lock()
        self.gt_receiver: Any = None
        self.defaults: dict[str, Any] = {"conf": 0.25, "tracker": "bytetrack", "predictor": "kalman_cv"}


def create_app(state: APIState | None = None) -> Any:
    from visionlab import __version__
    from visionlab.integrations.sdk import Perception
    from visionlab.models.manager import ModelSpec, get_model_manager, pretrained_specs

    state = state or APIState()
    app = FastAPI(title="VisionLab local API", version=__version__)
    app.state.vl = state

    def decode_image(data: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Body is not a decodable image")
        return img

    async def read_image(request: Request) -> np.ndarray:
        ctype = request.headers.get("content-type", "")
        if ctype.startswith("multipart/"):
            form = await request.form()
            f = form.get("image")
            if f is None:
                raise HTTPException(400, "multipart field 'image' missing")
            return decode_image(await f.read())  # type: ignore[union-attr]
        return decode_image(await request.body())

    def require_model() -> Any:
        if state.adapter is None:
            raise HTTPException(409, "No model loaded - POST /load first")
        return state.adapter

    def session(name: str, conf: float, tracker: str, predictor: str | None) -> Perception:
        key = f"{name}|{tracker}|{predictor}"
        if key not in state.sessions:
            state.sessions[key] = Perception(require_model(), tracker=tracker, predictor=predictor, conf=conf)
        p = state.sessions[key]
        p.pipeline.conf = conf
        return p

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__,
                "model": state.spec.to_dict() if state.spec else None,
                "backend": state.adapter.backend() if state.adapter else None,
                "classes": state.adapter.class_names if state.adapter else []}

    @app.get("/models")
    def models() -> list[dict[str, Any]]:
        return [s.to_dict() for s in pretrained_specs()]

    @app.post("/load")
    def load(spec: dict[str, Any]) -> dict[str, Any]:
        with state.lock:
            ms = ModelSpec.from_dict(spec)
            state.adapter = get_model_manager().acquire(ms, device=spec.get("device", "auto"),
                                                         precision=spec.get("precision", "auto"))
            state.spec = ms
            state.sessions.clear()
        return health()

    @app.post("/detect")
    async def detect(request: Request, conf: float = 0.25, imgsz: int | None = None, prompt: str | None = None) -> dict[str, Any]:
        img = await read_image(request)
        adapter = require_model()
        t0 = time.perf_counter()
        with state.lock:
            det = adapter.predict(img, conf=conf, imgsz=imgsz, prompt=prompt)
        return {"inference_ms": round((time.perf_counter() - t0) * 1000, 2), "image_size": [img.shape[1], img.shape[0]],
                "detections": det.to_list()}

    @app.post("/track")
    async def track(request: Request, session_id: str = "default", conf: float = 0.25, tracker: str = "bytetrack",
                    predictor: str | None = "kalman_cv", timestamp: float | None = None) -> dict[str, Any]:
        img = await read_image(request)
        with state.lock:
            res = session(session_id, conf, tracker, predictor).process(img, timestamp)
        return res.to_dict()

    @app.post("/reset")
    def reset(session_id: str = "default") -> dict[str, Any]:
        for k in [k for k in state.sessions if k.startswith(session_id + "|")]:
            del state.sessions[k]
        return {"reset": session_id}

    @app.get("/groundtruth")
    def groundtruth() -> dict[str, Any]:
        r = state.gt_receiver
        if r is None or not r.running:
            return {"running": False}
        fr = r.latest()
        return {"running": True, "frame": asdict(fr) if fr else None, "objects_seen": len(r.trajectories)}

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        params = socket.query_params
        tracker = params.get("tracker", "bytetrack")
        predictor = params.get("predictor", "kalman_cv") or None
        conf = float(params.get("conf", 0.25))
        sid = params.get("session_id", f"ws-{id(socket)}")
        try:
            while True:
                data = await socket.receive_bytes()
                img = decode_image(data)
                with state.lock:
                    if tracker == "none":
                        det = require_model().predict(img, conf=conf)
                        out: dict[str, Any] = {"detections": det.to_list()}
                    else:
                        out = session(sid, conf, tracker, predictor).process(img).to_dict()
                await socket.send_json(out)
        except WebSocketDisconnect:
            pass

    return app


class APIServerThread:
    """Runs uvicorn in a background thread so the desktop app can start/stop the API."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, state: APIState | None = None) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("The VisionLab API only binds to localhost")
        self.host, self.port = host, port
        self.state = state or APIState()
        self._server: Any = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import uvicorn

        config = uvicorn.Config(create_app(self.state), host=self.host, port=self.port, log_level="warning", lifespan="off")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True, name="visionlab-api")
        self._thread.start()
        for _ in range(50):
            if getattr(self._server, "started", False):
                break
            time.sleep(0.05)

    def stop(self) -> None:
        if self._server:
            self._server.should_exit = True
        if self._thread:
            self._thread.join(3)
        self._server = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


def main() -> None:
    import uvicorn

    from visionlab.models.manager import ModelSpec, get_model_manager
    from visionlab.models.registry import guess_architecture

    ap = argparse.ArgumentParser(description="VisionLab local API (localhost only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--architecture", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    state = APIState()
    if args.weights or args.architecture:
        arch = args.architecture or guess_architecture(args.weights)
        state.spec = ModelSpec(arch, args.weights, args.variant)
        state.adapter = get_model_manager().acquire(state.spec, device=args.device)
        log.info("Loaded %s on %s", state.spec.display_name, state.adapter.backend())
    uvicorn.run(create_app(state), host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
