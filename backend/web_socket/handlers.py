# backend/web_socket/handlers.py
import json
import time
from fastapi import APIRouter, Body, WebSocket, WebSocketDisconnect
import asyncio
from utils.settings import Thresholds, thresholds
from ocr.quality_checker import quality_checker
from ocr.personalausweis_ocr import personalausweis_ocr

class AppHandlers:
    def __init__(self):
        self.thresholds = thresholds
        self.router = APIRouter(prefix="/api", tags=["verification"])
        self._register_rest_routes()
        self.checker = quality_checker()
        self.ocr = personalausweis_ocr()
    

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
            return json.dumps({"type":"error","data":{"error":"invalid_json"}})

        if msg.get("type") == "ping":
            return json.dumps({"type":"pong","data":{"ok":True}})

        if msg.get("type") == "get_thresholds":
            return json.dumps({"type":"config","data": self.thresholds.model_dump()})

               # Bildverarbeitung (akzeptiert "image" + "image_frame")
        if msg.get("type") in ("image", "image_frame"):
            # --- Normalisierung beider Schemata ---
            b64_image = None
            frame_type = None

            if msg.get("type") == "image_frame":
                data = msg.get("data") or {}
                b64_image = data.get("image")
                frame_type = data.get("frame_type")
            elif msg.get("type") == "image":
                b64_image = msg.get("data")
                meta = msg.get("metadata") or {}
                frame_type = meta.get("captureMode")

            print(f"🔍 Received image: type={msg.get('type')}, frame_type={frame_type}, len={len(b64_image) if b64_image else 0}")

            if not b64_image:
                return json.dumps({"type":"error","data":{"error":"no_image"}})

            # Qualitätsprüfung (immer)
            is_stable, quality_score, issues, bgr = self.checker.check_image_quality(b64_image)
            print(f"✅ Quality: stable={is_stable}, score={quality_score:.3f}, issues={issues}")

            # Live-Qualität -> sofort Status zurück, kein OCR
            if frame_type in ("document_live", "quality_live"):
                return json.dumps({
                    "type": "quality_update",
                    "data": {
                        "score": round(float(quality_score), 3),
                        "ema": round(float(quality_score), 3),  # einfache EMA-Approx hier
                        "issues": issues,
                        "is_stable": bool(is_stable),
                        "stable_count": 1 if is_stable else 0,
                        "stable_needed": 3
                    }
                })

            # Einmaliger Dokument-Scan -> ggf. OCR
            if frame_type == "document":
                if is_stable and bgr is not None:
                    try:
                        print(f"🧾 Starting OCR processing… bgr_shape={getattr(bgr, 'shape', None)}")
                        # Run potentially blocking OCR in a thread with timeout
                        fields, face_b64 = await asyncio.wait_for(asyncio.to_thread(self.ocr.extract_fields, bgr), timeout=30.0)
                        print("🧾 OCR done. fields=", fields)
                        return json.dumps({
                            "type": "ocr_result",
                            "data": {
                                "status": "success",
                                "quality": round(quality_score, 2),
                                "issues": issues,
                                "fields": fields,
                                "photo": face_b64,
                                "nextStep": "hologram"
                            }
                        })
                    except asyncio.TimeoutError:
                        print("⏱️ OCR timed out")
                        return json.dumps({
                            "type": "error",
                            "data": {"error": "ocr_timeout", "message": "OCR exceeded 5s"}
                        })
                    except Exception as e:
                        err = str(e)
                        print(f"❌ OCR failed: {err}")
                        return json.dumps({
                            "type": "error",
                            "data": {"error": "ocr_failed", "message": err[:300]}
                        })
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

            # Unbekannter frame_type → Info zurück
            return json.dumps({"type":"error","data":{"error":f"unknown_frame_type:{frame_type}"}})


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
                        await ws.send_text(json.dumps({"type":"error","data":{"error":"invalid_json"}}))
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
                            # Wenn sogar Senden fehlschlägt, breche die Nachricht ab, aber halte die Schleife
                            pass

            except (WebSocketDisconnect, asyncio.CancelledError):
                pass
