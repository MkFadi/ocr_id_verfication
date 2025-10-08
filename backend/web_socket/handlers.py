# backend/web_socket/handlers.py
import json
import time
import os
import cv2
import asyncio
from fastapi import APIRouter, Body, WebSocket, WebSocketDisconnect
from utils.settings import Thresholds, thresholds
from ocr.quality_checker import quality_checker
from ocr.personalausweis_ocr import personalausweis_ocr
from ocr.hologram_detector import HologramDetector


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _timestamp_name(prefix="id-crop", ext=".jpg"):
    # z.B. id-crop_20251008_153322.jpg
    t = time.localtime()
    return f"{prefix}_{t.tm_year}{t.tm_mon:02d}{t.tm_mday:02d}_{t.tm_hour:02d}{t.tm_min:02d}{t.tm_sec:02d}{ext}"


def _frontend_folder_from_here() -> str:
    """
    Dieser Handler liegt unter backend/web_socket/handlers.py.
    Wir wollen ins Projekt-frontend/ speichern:
      <repo-root>/frontend/
    """
    here = os.path.abspath(os.path.dirname(__file__))                      # .../backend/web_socket
    root = os.path.abspath(os.path.join(here, "..", ".."))                 # .../ (Projektwurzel)
    frontend = os.path.join(root, "frontend")
    return frontend


class AppHandlers:
    def __init__(self):
        self.thresholds = thresholds
        self.router = APIRouter(prefix="/api", tags=["verification"])
        self._register_rest_routes()
        self.checker = quality_checker()
        self.ocr = personalausweis_ocr()
        self.holo = HologramDetector(min_changes=self.thresholds.hologram_min_changes)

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

    async def _handle_client_message(self, raw: str) -> str:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return json.dumps({"type": "error", "data": {"error": "invalid_json"}})

        if msg.get("type") == "ping":
            return json.dumps({"type": "pong", "data": {"ok": True}})

        if msg.get("type") == "get_thresholds":
            return json.dumps({"type": "config", "data": self.thresholds.model_dump()})

        # ==== Bild- / Frame-Nachrichten ====
        # Bildverarbeitung (akzeptiert "image" + "image_frame")
        if msg.get("type") in ("image", "image_frame"):
            # --- normalize both schemas ---
            b64_image = None
            frame_type = None

            if msg.get("type") == "image_frame":
                data = msg.get("data") or {}
                b64_image = data.get("image")
                frame_type = data.get("frame_type")
            else:  # "image"
                b64_image = msg.get("data")
                meta = msg.get("metadata") or {}
                frame_type = meta.get("captureMode")

            if not b64_image:
                return json.dumps({"type": "error", "data": {"error": "no_image"}})

            # Always compute quality (used for both live and holo) + bgr dekodiert
            is_stable, quality_score, issues, bgr = self.checker.check_image_quality(b64_image)

            # ---- LIVE QUALITY ----
            if frame_type in ("document_live", "quality_live"):
                return json.dumps({
                    "type": "quality_update",
                    "data": {
                        "score": round(float(quality_score), 3),
                        "ema": round(float(quality_score), 3),
                        "issues": issues,
                        "is_stable": bool(is_stable),
                        "stable_count": 1 if is_stable else 0,
                        "stable_needed": 3
                    }
                })

            # ---- HOLOGRAM RESET ----
            if frame_type in ("hologram_reset", "hologram.init", "hologram_reset_live"):
                self.holo.reset()
                return json.dumps({
                    "type": "hologram_update",
                    "data": {"reset": True, "progress": 0.0, "changes": 0, "needed": self.holo.min_changes}
                })

            # ---- HOLOGRAM LIVE ----
            if frame_type in ("hologram_live", "hologram"):
                done, payload = self.holo.update(b64_image, quality_ok=is_stable)
                return json.dumps(payload)

            # ---- DOCUMENT (single OCR) ----
            if frame_type == "document":
                if is_stable and bgr is not None:
                    # ⬇️ NEU: Kopie im frontend/ Ordner speichern (genau das Bild, das weiterverarbeitet wird)
                    try:
                        frontend_dir = _frontend_folder_from_here()
                        _ensure_dir(frontend_dir)
                        fname = _timestamp_name(prefix="id-crop", ext=".jpg")
                        save_path = os.path.join(frontend_dir, fname)
                        cv2.imwrite(save_path, bgr)
                        print(f"💾 ID-Crop gespeichert: {save_path}")
                    except Exception as _save_err:
                        # Nicht hart fehlschlagen – nur melden
                        print(f"⚠️ Konnte ID-Crop nicht speichern: {_save_err}")

                    try:
                        # OCR mit exakt diesem BGR (Raster-Crop)
                        fields, face_b64 = await asyncio.wait_for(
                            asyncio.to_thread(self.ocr.extract_fields, bgr),
                            timeout=30.0
                        )
                        payload = {
                            "type": "ocr_result",
                            "data": {
                                "status": "success",
                                "quality": round(quality_score, 2),
                                "issues": issues,
                                "fields": fields,
                                "photo": face_b64,
                                "nextStep": "hologram"
                            }
                        }
                        # Optional: Pfad der gespeicherten Kopie zurückgeben (nur zu Debugzwecken)
                        try:
                            payload["data"]["saved_path"] = save_path
                        except Exception:
                            pass
                        return json.dumps(payload)
                    except asyncio.TimeoutError:
                        return json.dumps({"type": "error", "data": {"error": "ocr_timeout"}})
                    except Exception as e:
                        return json.dumps({"type": "error", "data": {"error": "ocr_failed", "message": str(e)[:300]}})
                else:
                    return json.dumps({
                        "type": "verification_status",
                        "data": {
                            "status": "checking" if not is_stable else "ready",
                            "quality": round(quality_score, 2),
                            "issues": issues,
                            "nextStep": "document" if is_stable else None
                        }
                    })

            # Unknown
            return json.dumps({"type": "error", "data": {"error": f"unknown_frame_type:{frame_type}"}})

        # Fällt durch, wenn kein Bildtyp
        return json.dumps({"type": "error", "data": {"error": "unknown_message_type"}})

    def register_ws(self, app):
        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket):
            await ws.accept()

            ema = None
            alpha = 0.30
            stable_count = 0
            stable_needed = 3
            last_sent = 0.0

            try:
                while True:
                    raw = await ws.receive_text()
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        await ws.send_text(json.dumps({"type": "error", "data": {"error": "invalid_json"}}))
                        continue
                    try:
                        # --- LIVE-QUALITÄT (beide Formate) ---
                        is_live = False
                        b64 = None

                        if msg.get("type") == "image_frame":
                            data = msg.get("data") or {}
                            b64 = data.get("image")
                            is_live = (data.get("frame_type") in ("document_live", "quality_live"))
                        elif msg.get("type") == "image":
                            b64 = msg.get("data")
                            meta = msg.get("metadata") or {}
                            is_live = (meta.get("captureMode") in ("document_live", "quality_live"))

                        if is_live and b64:
                            is_stable, q, issues, _ = self.checker.check_image_quality(b64)
                            await ws.send_json({
                                "type": "quality_update",
                                "data": {
                                    "score": round(float(q), 3),
                                    "ema": round(float(q), 3),
                                    "issues": issues,
                                    "is_stable": bool(is_stable),
                                    "stable_count": 1 if is_stable else 0,
                                    "stable_needed": 3
                                }
                            })
                            continue

                        # --- alles andere an den Handler geben (z. B. einmaliger document-Scan) ---
                        resp = await self._handle_client_message(raw)
                        await ws.send_text(resp)
                    except Exception as e:
                        # Halte die Verbindung offen und melde den Fehler zum Client
                        err = str(e)
                        print(f"❌ WS message handling error: {err}")
                        try:
                            await ws.send_text(json.dumps({
                                "type": "error",
                                "data": {"error": "server_error", "message": err[:300]}
                            }))
                        except Exception:
                            pass

            except (WebSocketDisconnect, asyncio.CancelledError):
                pass
