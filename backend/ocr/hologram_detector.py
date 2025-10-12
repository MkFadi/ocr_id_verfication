from __future__ import annotations
import base64, cv2, numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

def _b64_to_bgr(b64_str: str) -> Optional[np.ndarray]:
    """Decode base64 image to BGR array"""
    if not b64_str or b64_str.strip() in ("data:,", ",", "data:image/jpeg;base64,", "data:image/png;base64,"):
        return None
    try:
        img_bytes = base64.b64decode(b64_str.split(",")[-1])
        if not img_bytes:
            return None
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"[HOLO] ⚠️ Fehler beim base64-Decode: {e}")
        return None

def _center_crop(img: np.ndarray, frac: float = 0.7) -> np.ndarray:
    """Center crop image with given fraction"""
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    return img[y1:y1+ch, x1:x1+cw]

def _lap_var(gray: np.ndarray) -> float:
    """Calculate Laplacian variance for sharpness"""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

@dataclass
class HoloState:
    last_spec: Optional[np.ndarray] = None
    last_mask_box: Optional[Tuple[int,int,int,int]] = None
    last_hsv_mean: Optional[np.ndarray] = None
    last_intensity: Optional[float] = None
    changes: int = 0
    frames_seen: int = 0
    done: bool = False

class HologramDetector:
    def __init__(
        self,
        min_changes: int = 5,
        min_spec_area_ratio: float = 0.005,
        max_spec_area_ratio: float = 0.15,
        min_xor_ratio: float = 0.004,
        min_hsv_delta: float = 4.0,
        max_global_intensity_delta: float = 6.0,
        min_sharpness: float = 35.0
    ):
        self.min_changes = int(min_changes)
        self.min_spec_area_ratio = float(min_spec_area_ratio)
        self.max_spec_area_ratio = float(max_spec_area_ratio)
        self.min_xor_ratio = float(min_xor_ratio)
        self.min_hsv_delta = float(min_hsv_delta)
        self.max_global_intensity_delta = float(max_global_intensity_delta)
        self.min_sharpness = float(min_sharpness)
        self.state = HoloState()

    def reset(self):
        self.state = HoloState()

    def _roi_holo_zone(self, roi: np.ndarray) -> np.ndarray:
        h, w = roi.shape[:2]
        y1, y2 = 0, int(0.55 * h)
        x1, x2 = int(0.45 * w), w
        return roi[y1:y2, x1:x2]

    def _specular_mask(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        H,S,V = cv2.split(hsv)
        v_thr = max(170, int(np.percentile(V, 90)))
        s_thr = min(80, int(np.percentile(S, 40)))
        spec = cv2.inRange(hsv, (0,0,v_thr), (179,s_thr,255))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        spec = cv2.morphologyEx(spec, cv2.MORPH_OPEN, k, iterations=1)
        spec = cv2.morphologyEx(spec, cv2.MORPH_DILATE, k, iterations=1)
        return spec

    def _largest_blob_box(self, mask: np.ndarray) -> Optional[Tuple[int,int,int,int]]:
        cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: return None
        c = max(cnts, key=cv2.contourArea)
        x,y,w,h = cv2.boundingRect(c)
        if w*h < 20: return None
        return (x,y,w,h)

    def _iou(self, boxA: Tuple[int,int,int,int], boxB: Tuple[int,int,int,int]) -> float:
        ax,ay,aw,ah = boxA; bx,by,bw,bh = boxB
        x1 = max(ax, bx); y1 = max(ay, by)
        x2 = min(ax+aw, bx+bw); y2 = min(ay+ah, by+bh)
        inter = max(0, x2-x1) * max(0, y2-y1)
        union = aw*ah + bw*bh - inter
        return float(inter) / float(union) if union > 0 else 0.0

    def update(self, b64_image: str, quality_ok: Optional[bool] = None) -> Tuple[bool, Dict]:
        if self.state.done or self.state.changes >= self.min_changes:
            return True, {
                "type": "hologram_result",
                "data": {"status":"success", "message":"Hologramm bereits erkannt ✅"}
            }

        bgr = _b64_to_bgr(b64_image)
        if bgr is None:
            return False, {"type":"hologram_update","data":{"error":"decode_failed"}}

        roi = _center_crop(bgr, 0.7)
        holo = self._roi_holo_zone(roi)
        h, w = holo.shape[:2]
        area = float(h*w)
        if area <= 0:
            return False, {"type":"hologram_update","data":{"error":"empty_area"}}

        gray = cv2.cvtColor(holo, cv2.COLOR_BGR2GRAY)
        sharp = _lap_var(gray)
        if sharp < self.min_sharpness:
            payload = {
                "type":"hologram_update",
                "data":{
                    "frames_seen": self.state.frames_seen+1,
                    "changes": self.state.changes,
                    "progress": round(self.state.changes/max(1,self.min_changes), 3),
                    "sharpness": round(sharp, 1),
                    "quality_guard": "too_blurry"
                }
            }
            self.state.frames_seen += 1
            return False, payload

        spec = self._specular_mask(holo)
        spec_area_ratio = float(np.count_nonzero(spec)) / area

        if not (self.min_spec_area_ratio <= spec_area_ratio <= self.max_spec_area_ratio):
            self.state.frames_seen += 1
            return False, {
                "type":"hologram_update",
                "data":{
                    "frames_seen": self.state.frames_seen,
                    "changes": self.state.changes,
                    "progress": round(self.state.changes/max(1,self.min_changes), 3),
                    "spec_area_ratio": round(spec_area_ratio, 4),
                    "filter":"spec_area_out_of_range"
                }
            }

        box = self._largest_blob_box(spec)

        hsv = cv2.cvtColor(holo, cv2.COLOR_BGR2HSV)
        hsv_mean = np.array([float(np.mean(hsv[...,0])),
                             float(np.mean(hsv[...,1])),
                             float(np.mean(hsv[...,2]))], dtype=np.float32)

        xor_ratio = 0.0
        hsv_shift = 0.0
        intensity_delta = 0.0

        if self.state.last_spec is not None:
            xor = cv2.bitwise_xor(spec, self.state.last_spec)
            xor_ratio = float(np.count_nonzero(xor)) / area

        mean_intensity = float(np.mean(gray))
        if self.state.last_intensity is not None:
            intensity_delta = abs(mean_intensity - self.state.last_intensity)

        if self.state.last_hsv_mean is not None:
            hsv_shift = float(np.linalg.norm(hsv_mean - self.state.last_hsv_mean))

        iou = 0.0
        if box is not None and self.state.last_mask_box is not None:
            iou = self._iou(box, self.state.last_mask_box)

        changed = False
        if box is not None:
            local_change = xor_ratio >= self.min_xor_ratio
            overlap_ok = (self.state.last_mask_box is None) or (iou >= 0.08)
            global_ok = intensity_delta <= self.max_global_intensity_delta
            quality_ok = (quality_ok is None) or bool(quality_ok)

            if local_change and overlap_ok and global_ok and quality_ok:
                changed = True
                self.state.changes += 1

        self.state.frames_seen += 1
        self.state.last_spec = spec
        self.state.last_hsv_mean = hsv_mean
        self.state.last_intensity = mean_intensity
        if box is not None:
            self.state.last_mask_box = box

        progress = min(1.0, self.state.changes / max(1, self.min_changes))
        if self.state.changes >= self.min_changes:
            self.state.done = True
            return True, {
                "type":"hologram_result",
                "data":{
                    "status":"success",
                    "message":"Hologramm erkannt ✅",
                    "frames_seen": self.state.frames_seen,
                    "changes": self.state.changes
                }
            }

        return False, {
            "type": "hologram_update",
            "data": {
                "frames_seen": self.state.frames_seen,
                "changes": self.state.changes,
                "progress": round(progress, 3),
                "changed": changed,
                "needed": self.min_changes
            }
        }


