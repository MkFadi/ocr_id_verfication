# backend/ocr/personalausweis_ocr.py
from typing import Dict, Tuple, List
import base64
import re

import cv2
import numpy as np
from paddleocr import PaddleOCR

from .preprocess import preprocess_for_ocr


class personalausweis_ocr:
    def __init__(self):
        """
        Initialisiert das OCR-Modell (Deutsch).
        - use_angle_cls: besser bei schräg gehaltenen Dokumenten
        - show_log: reduziert Konsolenrauschen
        """
        # Robust gegen unterschiedliche PaddleOCR-Versionen initialisieren
        self.ocr = None
        try:
            try:
                self.ocr = PaddleOCR(lang="de", use_angle_cls=True)
            except Exception:
                self.ocr = PaddleOCR(lang="german", use_angle_cls=True)
            print("✅ PaddleOCR initialisiert")
        except Exception as e:
            self.ocr = None
            print(f"⚠️ PaddleOCR nicht verfügbar: {e}")

    def extract_fields(self, bgr_image: np.ndarray) -> Tuple[Dict, str]:
        """
        Nimmt ein Ausweis-Bild (BGR-Format von OpenCV).
        Gibt ein Dictionary mit extrahierten Feldern + Passfoto (Base64) zurück.
        """
        print(f"🖼️ extract_fields: input_shape={bgr_image.shape}")

        # 1) Preprocessing
        proc = preprocess_for_ocr(bgr_image)
        print(f"🖨️ after preprocess: shape={proc.shape}")

        # PaddleOCR braucht 3-Kanal; ggf. von Gray -> BGR
        if proc.ndim == 2:
            proc = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)

        # **WICHTIG**: PaddleOCR mit RGB füttern
        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)

        # 2) OCR
        results = None
        if self.ocr is not None:
            print("📘 PaddleOCR: start")
            try:
                results = self.ocr.ocr(rgb, cls=True)
                print("📘 PaddleOCR: done")
            except Exception as e:
                print(f"⚠️ PaddleOCR failed at runtime: {e}")

        # 3) Ergebnisse in Textliste umwandeln (robust gegen Strukturvarianten)
        texts: List[str] = []
        try:
            if isinstance(results, (list, tuple)) and results:
                batch = results[0] or []
                for line in batch:
                    # line = [bbox, (text, confidence)]
                    if not isinstance(line, (list, tuple)) or len(line) < 2:
                        continue
                    text_part = line[1]
                    if isinstance(text_part, (list, tuple)) and text_part:
                        txt = text_part[0]
                    else:
                        txt = text_part
                    txt = (str(txt) if txt is not None else "").strip()
                    if txt:
                        texts.append(txt)
        except Exception as e:
            print(f"⚠️ PaddleOCR parsing failed: {e}")

        # --- Tesseract deaktiviert (optional später zuschaltbar) ---
        # import pytesseract
        # try:
        #     print("📗 Tesseract: start")
        #     tess_text = pytesseract.image_to_string(bgr_image, lang="deu")
        #     tess_lines = [line.strip() for line in tess_text.split("\n") if line.strip()]
        #     for line in tess_lines:
        #         if line not in texts:
        #             texts.append(line)
        #     print("📗 Tesseract: done")
        # except Exception as e:
        #     print(f"⚠️ Tesseract failed: {e}")

        full_text = " ".join(texts).lower()
        print(f"✅ OCR-Ergebnisse: {texts}")

        # 4) Felder extrahieren
        fields: Dict[str, str] = {}

        # Nachname / Vorname
        for i, word in enumerate(texts):
            wl = word.lower()
            if "nachname" in wl or "familienname" in wl:
                if i + 1 < len(texts):
                    fields["nachname"] = texts[i + 1]
            if "vorname" in wl or "vornamen" in wl:
                if i + 1 < len(texts):
                    fields["vornamen"] = texts[i + 1]

        # Geburtsdatum
        m = re.search(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", full_text)
        if m:
            fields["geburtsdatum"] = m.group()

        # Ausweisnummer (häufig 9-stellig alphanumerisch)
        m = re.search(r"\b[A-Z0-9]{9}\b", full_text)
        if m:
            fields["ausweisnummer"] = m.group()

        # Gültig bis
        m = re.search(r"(gültig bis|gueltig bis|gültig|valid)\s*(\d{1,2}\.\d{1,2}\.\d{4})", full_text)
        if m:
            fields["gueltig_bis"] = m.group(2)

        # Staatsangehörigkeit
        if "deutsch" in full_text:
            fields["staatsangehoerigkeit"] = "DEUTSCH"

        # Geburtsort (heuristisch)
        if "geburtsort" in full_text:
            idx = full_text.find("geburtsort")
            snippet = full_text[idx:].split()
            if len(snippet) > 1:
                fields["geburtsort"] = snippet[1].upper()

        print(f"✅ Extracted fields: {fields}")

        # 5) Passfoto heuristisch ausschneiden (linker Bereich)
        h, w = bgr_image.shape[:2]
        y1, y2 = int(0.2 * h), int(0.7 * h)
        x1, x2 = int(0.05 * w), int(0.35 * w)
        face = bgr_image[y1:y2, x1:x2]

        # Base64-JPEG
        _, buf = cv2.imencode(".jpg", face)
        face_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

        return fields, face_b64
