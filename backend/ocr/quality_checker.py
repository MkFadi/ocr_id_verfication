# backend/ocr/quality_checker.py
import cv2, base64, numpy as np
from typing import Tuple, List

class quality_checker:
    def __init__(self):
        pass

    def _b64_to_bgr(self, b64_str: str):
        """
        Hilfsfunktion: Base64 -> OpenCV BGR-Array.
        Robust gegen leere/nicht-bildhafte Strings (z. B. "data:," für Reset).
        """
        try:
            if not b64_str:
                return None
            # "data:...;base64,XXXX" → nur den Payload nehmen
            if "," in b64_str:
                payload = b64_str.split(",", 1)[1]
            else:
                payload = b64_str
            if not payload.strip():
                return None
            img_bytes = base64.b64decode(payload)
            if not img_bytes:
                return None
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            if arr.size == 0:
                return None
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return bgr
        except Exception:
            return None

    def check_image_quality(self, b64_image: str) -> Tuple[bool, float, List[str], np.ndarray]:
        """
        Prüft ein Base64-Bild auf Qualität.
        Returns:
            is_stable (bool): Ob Bild brauchbar ist
            quality_score (float 0–1): Gesamtqualität
            issues (List[str]): Liste erkannter Probleme
            bgr (np.ndarray): OpenCV-Bild für OCR
        """

        issues: List[str] = []
        bgr = self._b64_to_bgr(b64_image)
        if bgr is None:
            return False, 0.0, ["decode_failed"], None

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # 1. Schärfe (Laplacian Varianz)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharp_score = min(1.0, lap_var / 300.0)   # normalisiert
        if sharp_score < 0.4:
            issues.append("low_sharpness")

        # 2. Helligkeit (Mittelwert)
        mean_brightness = float(np.mean(gray)) / 255.0
        bright_score = 1.0 - abs(mean_brightness - 0.6)  # ideal ~0.6
        if mean_brightness < 0.3 or mean_brightness > 0.85:
            issues.append("bad_brightness")

        # 3. Kontrast (Standardabweichung)
        contrast = float(np.std(gray)) / 128.0
        contrast_score = min(1.0, contrast)
        if contrast < 0.2:
            issues.append("low_contrast")

        # 4. Bewegungsunschärfe (Gradientenstärke)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        motion_metric = np.mean(np.abs(sobelx)) + np.mean(np.abs(sobely))
        motion_score = min(1.0, motion_metric / 50.0)

        # Gesamtqualität = gewichtetes Mittel
        quality = 0.35 * sharp_score + 0.25 * bright_score + 0.25 * contrast_score + 0.15 * motion_score

        # stable wenn Score >= 0.6 und nicht zu viele Probleme
        is_stable = quality >= 0.45 and len(issues) <= 1

        return is_stable, float(quality), issues, bgr
