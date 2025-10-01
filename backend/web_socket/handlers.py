# backend/web_socket/handlers.py
import json
import time
from fastapi import APIRouter, Body, WebSocket, WebSocketDisconnect
from utils.settings import Thresholds, thresholds

class AppHandlers:
    def __init__(self):
        self.thresholds = thresholds
        self.router = APIRouter(prefix="/api", tags=["verification"])
        self._register_rest_routes()

    # ==== REST ====
    def _register_rest_routes(self):
        @self.router.get("/status")
        def status():
            return {"status": "ok", "time": time.time()}

        @self.router.get("/config")
        def get_config():
            return self.thresholds.model_dump()

        @self.router.post("/config")
        def set_config(cfg: Thresholds = Body(...)):
            self.thresholds.quality_min = cfg.quality_min
            self.thresholds.face_match_min = cfg.face_match_min
            self.thresholds.hologram_min_changes = cfg.hologram_min_changes
            return {"status": "updated", **self.thresholds.model_dump()}

    # ==== WebSocket ====
    async def _handle_client_message(self, raw: str) -> str:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return json.dumps({"type":"error","data":{"error":"invalid_json"}})

        if msg.get("type") == "ping":
            return json.dumps({"type":"pong","data":{"ok":True}})

        if msg.get("type") == "get_thresholds":
            return json.dumps({"type":"config","data": self.thresholds.model_dump()})

        return json.dumps({"type":"instruction","data":{"status":"ok","echo":msg}})

    def register_ws(self, app):
        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket):
            await ws.accept()
            try:
                while True:
                    raw = await ws.receive_text()
                    resp = await self._handle_client_message(raw)
                    await ws.send_text(resp)
            except WebSocketDisconnect:
                pass
