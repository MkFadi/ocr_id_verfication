# face_verification/face_verify.py
import os
import time
import json
import logging
from typing import Optional, Tuple, List, Dict, Any
import cv2
import numpy as np
from numpy.linalg import norm

try:
    from insightface.app import FaceAnalysis
except Exception:
    FaceAnalysis = None

logger = logging.getLogger("face_verify")

# ---------- Utils ----------
def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (norm(a) * norm(b) + 1e-8))

def variance_of_laplacian(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def detect_best_face_embedding(img_bgr: np.ndarray, app: "FaceAnalysis", min_size: int):
    faces = app.get(img_bgr)
    if not faces:
        return None, None, []
    # sortiere nach Fläche (größtes Gesicht)
    faces_sorted = sorted(
        faces,
        key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]),
        reverse=True
    )
    f = faces_sorted[0]
    x1, y1, x2, y2 = map(int, f.bbox)
    if max(x2 - x1, y2 - y1) < min_size:
        return None, None, faces_sorted
    return f.normed_embedding, (x1, y1, x2, y2), faces_sorted

def _prep_id_image(id_img: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(id_img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    y_eq = clahe.apply(y)
    id_img = cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2BGR)
    id_img = cv2.convertScaleAbs(id_img, alpha=1.15, beta=15)
    id_img = cv2.resize(id_img, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    return id_img

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _now_ts() -> str:
    t = time.localtime()
    return f"{t.tm_year}{t.tm_mon:02d}{t.tm_mday:02d}_{t.tm_hour:02d}{t.tm_min:02d}{t.tm_sec:02d}"

# ---------- Public: FaceVerifier ----------
class FaceVerifier:
    _app_cache: Optional["FaceAnalysis"] = None
    _chosen_model = "buffalo_l"
    _det_size = (800, 800)

    def __init__(
        self,
        min_size: int = 120,
        min_sharp: float = 80.0,
        *,
        debug: bool = False,
        debug_dir: Optional[str] = None,
        save_every: int = 1,
        save_crops: bool = True,
        max_keep: int = 500
    ):
        self.min_size = int(min_size)
        self.min_sharp = float(min_sharp)
        self.debug = bool(debug)
        self.debug_dir = debug_dir
        self.save_every = max(1, int(save_every))
        self.save_crops = bool(save_crops)
        self.max_keep = max(1, int(max_keep))

        if FaceAnalysis is None:
            raise RuntimeError("InsightFace/FaceAnalysis nicht verfügbar (im venv-face installieren).")

        # WICHTIG: NICHT sofort prepare() – wir wählen Modell/size beim Enroll
        if FaceVerifier._app_cache is None:
            FaceVerifier._app_cache = FaceAnalysis(providers=['CPUExecutionProvider'])
        self.app = FaceVerifier._app_cache

        self.id_embedding: Optional[np.ndarray] = None
        self._frame_idx = 0
        self._saved_count = 0

        # gemerkte Wahl aus Enroll (für Live konsistent nutzen)
        self._enroll_model: str = self._chosen_model
        self._enroll_det: Tuple[int, int] = self._det_size



    # ---------- Debug Helpers ----------
    def _maybe_save(self, kind: str, img: np.ndarray, suffix: str = "") -> Optional[str]:
        if not (self.debug and self.debug_dir):
            return None
        idx = self._frame_idx
        # einfache Rotation
        if self._saved_count >= self.max_keep:
            self._saved_count = 0
        ts = _now_ts()
        name = f"{idx:06d}_{ts}{suffix}.jpg"
        if kind == "frame":
            path = os.path.join(self.debug_dir, "frames", name)
        else:
            path = os.path.join(self.debug_dir, "crops", name)
        try:
            _ensure_dir(os.path.dirname(path))
            cv2.imwrite(path, img)
            self._saved_count += 1
            return path
        except Exception as e:
            logger.warning("[face] save_failed %s", str(e))
            return None

    def _log(self, tag: str, data: Dict[str, Any]):
        if self.debug:
            try:
                logger.debug("[face] %s %s", tag, json.dumps(data, ensure_ascii=False))
            except Exception:
                # Fallback, falls json nicht serialisiert
                logger.debug("[face] %s %r", tag, data)

    def _prepare(self, model_name: str, det_size: Tuple[int,int]):
        # InsightFace FaceAnalysis kann dynamisch neu vorbereitet werden
        # (kostet etwas Zeit, aber wir machen das nur bei Enroll/Modellwechsel)
        self.app.name = model_name
        self.app.prepare(ctx_id=0, det_size=det_size)
        self._log("prepare", {"model": model_name, "det_size": list(det_size)})

    # --- Einschreiben des Ausweisfotos ---
    def enroll_id_from_bgr(self, id_bgr: np.ndarray) -> Tuple[bool, str]:
        start = time.perf_counter()
        if id_bgr is None or id_bgr.size == 0:
            self._log("enroll", {"ok": False, "reason": "leeres_id_bild"})
            return False, "leeres_id_bild"

        h0, w0 = id_bgr.shape[:2]
        proc = _prep_id_image(id_bgr)
        h1, w1 = proc.shape[:2]

        # ==== genau wie dein CLI: mehrere Modelle und det_sizes ====
        attempts: List[Tuple[str, Tuple[int,int], int]] = [
            ("buffalo_l", (800, 800),  max(60, self.min_size-40)),
            ("buffalo_l", (1280,1280), 60),
            ("buffalo_l", (1600,1600), 50),
            ("buffalo_sc", (1280,1280), 50),
            ("buffalo_sc", (1600,1600), 40),
        ]

        emb = None; box = None
        used = None
        faces_found = 0

        for model_name, det_size, min_sz in attempts:
            try:
                self._prepare(model_name, det_size)
            except Exception as e:
                self._log("enroll_try_prepare_fail", {"model": model_name, "det_size": det_size, "err": str(e)})
                continue
            emb_try, box_try, faces_try = detect_best_face_embedding(proc, self.app, min_size=min_sz)
            faces_found = max(faces_found, len(faces_try) if faces_try else 0)
            if emb_try is not None and box_try is not None:
                emb, box, used = emb_try, box_try, (model_name, det_size, min_sz)
                break

        if emb is None or box is None:
            self._log("enroll", {
                "ok": False, "reason": "kein_gesicht_im_ausweis",
                "orig_size": [h0, w0], "proc_size": [h1, w1],
                "faces_found": faces_found,
                "dt_total_ms": round((time.perf_counter()-start)*1000, 2),
            })
            return False, "kein_gesicht_im_ausweis"

        # Wahl merken für Live
        self._enroll_model = used[0] if used else self._chosen_model
        self._enroll_det   = used[1] if used else self._det_size

        self.id_embedding = emb.astype(np.float32, copy=True)

        x1,y1,x2,y2 = box
        crop_path = None
        if self.save_crops:
            crop = proc[y1:y2, x1:x2]
            crop_path = self._maybe_save("crop", crop, suffix="_enroll")

        self._log("enroll", {
            "ok": True,
            "box": [int(x1),int(y1),int(x2),int(y2)],
            "orig_size": [h0, w0], "proc_size": [h1, w1],
            "used_model": self._enroll_model, "used_det": list(self._enroll_det),
            "faces_found": faces_found,
            "crop_path": crop_path,
            "dt_total_ms": round((time.perf_counter()-start)*1000, 2),
        })
        return True, "ok"

    # --- Live-Frame → optional in den Vergleich nehmen ---
    def live_step(self, frame_bgr: np.ndarray) -> Tuple[Optional[float], dict]:
        self._frame_idx += 1
        t0 = time.perf_counter()

        if frame_bgr is None or frame_bgr.size == 0:
            info = {"error": "leerer_frame", "frame_idx": self._frame_idx}
            self._log("live", info)
            return None, info

        # Nutze die beim Enroll gewählte Konfiguration
        try:
            self._prepare(self._enroll_model, self._enroll_det)
        except Exception as e:
            self._log("live_prepare_fail", {"err": str(e), "model": self._enroll_model, "det_size": self._enroll_det})

        h, w = frame_bgr.shape[:2]
        frame_path = None
        if (self.debug and self.debug_dir) and (self._frame_idx % self.save_every == 0):
            frame_path = self._maybe_save("frame", frame_bgr)

        t_det0 = time.perf_counter()
        emb, box, faces = detect_best_face_embedding(frame_bgr, self.app, self.min_size)
        t_det1 = time.perf_counter()

        if emb is None or box is None:
            info = {
                "status": "no_face",
                "frame_idx": self._frame_idx,
                "faces_found": len(faces) if faces is not None else 0,
                "frame_size": [h, w],
                "frame_path": frame_path,
                "model": self._enroll_model,
                "det_size": list(self._enroll_det),
                "dt_det_ms": round((t_det1 - t_det0)*1000, 2),
                "dt_total_ms": round((time.perf_counter()-t0)*1000, 2),
            }
            self._log("live", info)
            return None, info
        ...
        """
        Gibt (similarity|None, info) zurück.
        similarity==None → kein brauchbares Gesicht/zu unscharf.
        info enthält umfangreiche Debug-Infos (Timings, Box, Pfade, etc.)
        """
        self._frame_idx += 1
        t0 = time.perf_counter()

        if frame_bgr is None or frame_bgr.size == 0:
            info = {"error": "leerer_frame", "frame_idx": self._frame_idx}
            self._log("live", info)
            return None, info

        h, w = frame_bgr.shape[:2]
        frame_path = None
        if (self.debug and self.debug_dir) and (self._frame_idx % self.save_every == 0):
            frame_path = self._maybe_save("frame", frame_bgr)

        t_det0 = time.perf_counter()
        emb, box, faces = detect_best_face_embedding(frame_bgr, self.app, self.min_size)
        t_det1 = time.perf_counter()

        if emb is None or box is None:
            info = {
                "status": "no_face",
                "frame_idx": self._frame_idx,
                "faces_found": len(faces) if faces is not None else 0,
                "frame_size": [h, w],
                "frame_path": frame_path,
                "dt_det_ms": round((t_det1 - t_det0)*1000, 2),
                "dt_total_ms": round((time.perf_counter()-t0)*1000, 2),
            }
            self._log("live", info)
            return None, info

        x1,y1,x2,y2 = box
        face = frame_bgr[y1:y2, x1:x2]
        sharp = 0.0
        if face is not None and face.size > 0:
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            sharp = variance_of_laplacian(gray)

        if sharp < self.min_sharp:
            crop_path = None
            if self.save_crops and (self._frame_idx % self.save_every == 0):
                crop_path = self._maybe_save("crop", face, suffix="_blurry")
            info = {
                "status": "blurry",
                "frame_idx": self._frame_idx,
                "sharpness": float(sharp),
                "bbox": [int(v) for v in box],
                "frame_size": [h, w],
                "frame_path": frame_path,
                "crop_path": crop_path,
                "dt_det_ms": round((t_det1 - t_det0)*1000, 2),
                "dt_total_ms": round((time.perf_counter()-t0)*1000, 2),
            }
            self._log("live", info)
            return None, info

        if self.id_embedding is None:
            info = {"error": "no_id_enrolled", "frame_idx": self._frame_idx}
            self._log("live", info)
            return None, info

        t_sim0 = time.perf_counter()
        sim = cos_sim(self.id_embedding, emb)
        t_sim1 = time.perf_counter()

        crop_path = None
        if self.save_crops and (self._frame_idx % self.save_every == 0):
            crop_path = self._maybe_save("crop", face, suffix="_ok")

        info = {
            "status": "ok",
            "frame_idx": self._frame_idx,
            "similarity": float(sim),
            "sharpness": float(sharp),
            "bbox": [int(v) for v in box],
            "faces_found": len(faces) if faces is not None else 0,
            "frame_size": [h, w],
            "frame_path": frame_path,
            "crop_path": crop_path,
            "dt_det_ms": round((t_det1 - t_det0)*1000, 2),
            "dt_sim_ms": round((t_sim1 - t_sim0)*1000, 2),
            "dt_total_ms": round((time.perf_counter()-t0)*1000, 2),
        }
        self._log("live", info)
        # für Rückwärtskompatibilität: similarity separat und info-Dict mit allem Drum&Dran
        return float(sim), info
