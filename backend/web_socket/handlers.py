import asyncio, base64, json, logging, os, time
import cv2
import numpy as np
from fastapi import APIRouter, Body, WebSocket, WebSocketDisconnect
from numpy.linalg import norm

# Project imports
from utils.settings import Thresholds, thresholds
from ocr.quality_checker import quality_checker
from ocr.personalausweis_ocr import personalausweis_ocr
from ocr.hologram_detector import HologramDetector
from face_verification.face_verify import FaceVerifier

# Optional imports
try:
    from insightface.app import FaceAnalysis
except Exception:
    FaceAnalysis = None

logging.basicConfig(level=logging.DEBUG)

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _timestamp_name(prefix="id-crop", ext=".jpg"):
    t = time.localtime()
    return f"{prefix}_{t.tm_year}{t.tm_mon:02d}{t.tm_mday:02d}_{t.tm_hour:02d}{t.tm_min:02d}{t.tm_sec:02d}{ext}"

def _frontend_folder_from_here() -> str:
    """Get frontend folder path from current location."""
    here = os.path.abspath(os.path.dirname(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    return os.path.join(root, "frontend")


class AppHandlers:
    def __init__(self):
        self.thresholds = thresholds
        self.router = APIRouter(prefix="/api", tags=["verification"])
        self._register_rest_routes()
        self.checker = quality_checker()
        self.ocr = personalausweis_ocr()
        self.holo = HologramDetector(min_changes=self.thresholds.hologram_min_changes)
        self.face = None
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
                    # ⬇️ Kopie im frontend/ Ordner speichern (fester Name = überschreibt alte)
                    try:
                        frontend_dir = _frontend_folder_from_here()
                        _ensure_dir(frontend_dir)
                        fname = "id-crop_latest.jpg"  # Fester Name - überschreibt immer
                        save_path = os.path.join(frontend_dir, fname)
                        cv2.imwrite(save_path, bgr)
                        print(f"💾 ID-Crop gespeichert (überschrieben): {save_path}")
                    except Exception as _save_err:
                        # Nicht hart fehlschlagen – nur melden
                        print(f"⚠️ Konnte ID-Crop nicht speichern: {_save_err}")

                    try:
                        # 1) Glare/Spiegelung reduzieren (für Hologramm-Reflexionen)
                        # Konvertiere zu HSV
                        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                        h, s, v = cv2.split(hsv)
                        
                        # Finde sehr helle Bereiche (Glare = V > 240)
                        glare_mask = cv2.threshold(v, 240, 255, cv2.THRESH_BINARY)[1]
                        
                        # Inpaint: Fülle Glare-Bereiche mit umgebender Information
                        bgr = cv2.inpaint(bgr, glare_mask, 3, cv2.INPAINT_TELEA)
                        
                        # 2) Schärfung (aggressiv)
                        blurred = cv2.GaussianBlur(bgr, (0, 0), 2.5)
                        bgr = cv2.addWeighted(bgr, 2.0, blurred, -1.0, 0)

                        # OCR mit exakt diesem BGR (Raster-Crop)
                        fields, face_b64 = await asyncio.wait_for(
                            asyncio.to_thread(self.ocr.extract_fields, bgr),
                            timeout=30.0
                        )
                        
                        # AUTO-ENROLL: Speichere das volle ID-Crop für Face-Verification
                        # (nicht das kleine Passfoto, sondern das ganze Kartenbild)
                        try:
                            ok_enc, buf_full = cv2.imencode(".jpg", bgr)
                            if ok_enc:
                                id_full_b64 = "data:image/jpeg;base64," + base64.b64encode(buf_full).decode("utf-8")
                            else:
                                id_full_b64 = None
                        except Exception:
                            id_full_b64 = None
                        
                        payload = {
                            "type": "ocr_result",
                            "data": {
                                "status": "success",
                                "quality": round(quality_score, 2),
                                "issues": issues,
                                "fields": fields,
                                "photo": face_b64,
                                "id_full_b64": id_full_b64,  # Volle Karte für Face-Enroll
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

            # --- Face-Match Sessionstate (nur für diese WS-Verbindung) ---
            face_enrolled = False
            face_threshold = float(self.thresholds.face_match_min)  # kommt aus deinem /config
            face_frames_ok = 0
            face_last_sim = None
            face_needed = 3  # Schnellere Verifikation mit 3 Frames
            face_result_sent = False  # Flag: Finales Ergebnis bereits gesendet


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
                      
                        # --- FACE: Reset (für erneuten Versuch) ---
                        if msg.get("type") == "face_reset":
                            face_result_sent = False
                            face_frames_ok = 0
                            face_last_sim = None
                            
                            # DEBUG-FILES LEEREN
                            try:
                                import shutil
                                debug_dirs = [
                                    os.path.join(_frontend_folder_from_here(), "debug_face"),
                                    os.path.join(_frontend_folder_from_here(), "debug_face_input")
                                ]
                                for d in debug_dirs:
                                    if os.path.exists(d):
                                        shutil.rmtree(d)
                                        print(f"🗑️  Debug-Ordner geleert: {d}")
                            except Exception as clean_err:
                                print(f"⚠️  Debug-Clean fehlgeschlagen: {clean_err}")
                            
                            await ws.send_json({"type": "face_reset_ok"})
                            continue
                      
                        # --- FACE: Enroll & Live ---
                        if msg.get("type") == "image":
                            meta = (msg.get("metadata") or {})
                            capmode = meta.get("captureMode")
                            b64 = msg.get("data")

                            # nur für unsere Face-Modes zuständig
                            if capmode in ("face_enroll", "face_live"):
                                # lazy init genau einmal
                                if self.face is None:
                                    try:
                                        debug_dir = os.path.join(_frontend_folder_from_here(), "debug_face")
                                        self.face = FaceVerifier(min_size=max(120, int(self.thresholds.min_face_size) if hasattr(self.thresholds, "min_face_size") else 120),
                                            min_sharp=50.0,  # Weniger streng für schnellere Verifikation
                                            debug=True,
                                            debug_dir=debug_dir,
                                            save_every=1,
                                            save_crops=True,
                                            max_keep=1000
                                        )
                                    except Exception as fe:
                                        await ws.send_json({"type": "error", "data": {"error": "face_init_failed", "message": str(fe)[:200]}})
                                        continue

                                # FACE ENROLL: Ausweisfoto → Referenz setzen
                                if capmode == "face_enroll":
                                    # DEBUG-FILES LEEREN vor neuem Enroll
                                    try:
                                        import shutil
                                        debug_dirs = [
                                            os.path.join(_frontend_folder_from_here(), "debug_face"),
                                            os.path.join(_frontend_folder_from_here(), "debug_face_input")
                                        ]
                                        for d in debug_dirs:
                                            if os.path.exists(d):
                                                shutil.rmtree(d)
                                                print(f"🗑️  Debug-Ordner geleert: {d}")
                                    except Exception as clean_err:
                                        print(f"⚠️  Debug-Clean fehlgeschlagen: {clean_err}")
                                    
                                    is_stable, q, issues, bgr = self.checker.check_image_quality(b64)
                                    if bgr is None:
                                        await ws.send_json({"type": "error", "data": {"error": "face_enroll_decode_failed"}})
                                        continue
                                    
                                    # DEBUG: Speichere das Bild, das zum Face-Enroll verwendet wird
                                    try:
                                        debug_face_dir = os.path.join(_frontend_folder_from_here(), "debug_face_input")
                                        _ensure_dir(debug_face_dir)
                                        debug_path = os.path.join(debug_face_dir, f"face_enroll_input_{_timestamp_name(prefix='', ext='')}.jpg")
                                        cv2.imwrite(debug_path, bgr)
                                        print(f"🔍 Face-Enroll Input gespeichert: {debug_path}")
                                        print(f"   Größe: {bgr.shape[1]}x{bgr.shape[0]} (WxH)")
                                    except Exception as dbg_err:
                                        print(f"⚠️ Debug-Save fehlgeschlagen: {dbg_err}")
                                    
                                    ok, reason = self.face.enroll_id_from_bgr(bgr)
                                    face_enrolled = bool(ok)
                                    face_frames_ok = 0
                                    face_last_sim = None
                                    await ws.send_json({
                                        "type": "face_enroll_ok" if ok else "face_error",
                                        "data": {
                                            "status": reason,
                                            "quality": float(q),
                                            "issues": issues,
                                            "used_model": getattr(self.face, "_enroll_model", None),
                                            "used_det":   list(getattr(self.face, "_enroll_det", [])) if getattr(self.face, "_enroll_det", None) else None
                                        }
                                    })

                                    continue  # <— WICHTIG: nicht weiterfallen lassen!

                                # FACE LIVE: Webcam-Frames → Similarity
                                if capmode == "face_live":
                                    if not face_enrolled:
                                        await ws.send_json({"type": "face_error", "data": {"error": "no_id_enrolled"}})
                                        continue
                                    
                                    # Ignoriere weitere Frames, wenn finales Ergebnis bereits gesendet wurde
                                    if face_result_sent:
                                        continue

                                    is_stable, q, issues, bgr = self.checker.check_image_quality(b64)
                                    if bgr is None:
                                        await ws.send_json({"type": "face_error", "data": {"error": "decode_failed"}})
                                        continue

                                    sim, info = self.face.live_step(bgr)
                                    if sim is None:
                                        await ws.send_json({
                                            "type": "face_update",
                                            "data": {
                                                "ok": False,
                                                "reason": info.get("status") or info.get("error"),
                                                "sharpness": info.get("sharpness", 0.0),
                                                "threshold": face_threshold,
                                                "frames_ok": face_frames_ok,
                                                "frames_needed": face_needed,
                                                "debug": info,
                                            }
                                        })
                                        continue

                                    face_last_sim = float(sim)
                                    face_frames_ok += 1

                                    await ws.send_json({
                                        "type": "face_update",
                                        "data": {
                                            "ok": True,
                                            "similarity": round(face_last_sim, 4),
                                            "threshold": face_threshold,
                                            "frames_ok": face_frames_ok,
                                            "frames_needed": face_needed,
                                            "debug": info,
                                        }
                                    })

                                    if face_frames_ok >= face_needed and not face_result_sent:
                                        decision = "APPROVE" if face_last_sim >= face_threshold else "REJECT"
                                        await ws.send_json({
                                            "type": "face_result",
                                            "data": {
                                                "decision": decision,
                                                "similarity": round(face_last_sim, 4),
                                                "threshold": face_threshold
                                            }
                                        })
                                        face_result_sent = True  # Markiere: finales Ergebnis wurde gesendet
                                        print(f"✅ Face-Verifikation abgeschlossen: {decision} (sim={face_last_sim:.4f})")
                                    continue  # <— WICHTIG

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
