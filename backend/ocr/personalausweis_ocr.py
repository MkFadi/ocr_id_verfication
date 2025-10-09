# backend/ocr/personalausweis_ocr.py
import re, cv2, os, time, base64
import numpy as np
from rapidocr_onnxruntime import RapidOCR

# ================== Konstante Layout-Relationen (ID-1 Karte) ==================
# Karte: 85.60 × 54.00 mm (ISO/IEC 7810 ID-1)
# Foto:  35 × 45 mm  → relativ zur Karte:
W_REL_PHOTO = (35.0+10.0) / 85.6      # ≈ 0.409345 der Kartenbreite
H_REL_PHOTO = 45.0 / 54.0      # = 0.833333 der Kartenhöhe
TOP_REL     = 4.5  / 54.0      # 4.5mm Rand oben (vertikal mittig) → ≈ 0.083333
LEFT_REL_MM = 6.5              # geschätzter linker Rand in Millimeter (nPA-Vorderseite)
LEFT_REL    = LEFT_REL_MM / 85.6   # ≈ 0.07594 der Kartenbreite

# ========================== OCR Singleton =====================================
_rapidocr = None

def get_ocr():
    global _rapidocr
    if _rapidocr is None:
        print("📘 Initialisiere RapidOCR...")
        _rapidocr = RapidOCR()
    return _rapidocr


def extract_fields(texts):
    """Extrahiere strukturierte Felder aus erkannter Textliste."""
    joined = " ".join(texts)

    data = {
        "Nachname": None,
        "Vorname": None,
        "Geburtsdatum": None,
        "Ablaufdatum": None,
        "Ausweisnummer": None,
        "Staatsangehörigkeit": None,
        "Ausstellungsort": None,
    }

    # --- Hilfsfunktion für Datumsnormalisierung ---
    def _norm_date(s: str) -> str:
        s = s.replace('/', '.').replace('-', '.')
        parts = s.split('.')
        if len(parts) >= 3:
            d, m, y = parts[0], parts[1], parts[2]
            try:
                d_i = int(d); m_i = int(m)
            except Exception:
                return s
            if len(y) == 2:
                y = ('20' + y) if int(y) < 50 else ('19' + y)
            return f"{d_i:02d}.{m_i:02d}.{y}"
        return s

    # --- Muster (typisch auf DE-Perso) ---
    nachname = re.search(r"Name\S*\s+([A-ZÄÖÜß]+)", joined)
    
    vorname  = re.search(r"Vornamen\S*\s+([A-ZÄÖÜ][a-zäöüßA-ZÄÖÜ]+)", joined)
    date_any = r"(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})"
    geburtsdatum = re.search(date_any, joined)
    ablauf = re.search(r"(gültig\s*bis|gueltig\s*bis|gültig|gueltig|valid)\D{0,10}" + date_any, joined, flags=re.I)
    ausweisnr = re.search(r"\b([A-Z0-9]{5,10})\b", joined)
    staats    = re.search(r"(DEUTSCH|GERMAN|ALLEMAGNE)", joined)
    ort       = re.search(r"BERLIN|HAMBURG|MÜNCHEN|KÖLN|FRANKFURT", joined)

    if nachname: data["Nachname"] = nachname.group(1).title()
    if vorname:  data["Vorname"]  = vorname.group(1).title()
    if geburtsdatum: data["Geburtsdatum"] = _norm_date(geburtsdatum.group(1))
    if ablauf:
        # Gruppe 2 enthält das Datum, falls vorhanden
        ablauf_raw = ablauf.group(2) if (ablauf.lastindex and ablauf.lastindex >= 2) else ablauf.group(1)
        data["Ablaufdatum"] = _norm_date(ablauf_raw)
    else:
        # Fallback: letztes Datum im Text als Ablaufdatum nehmen
        all_dates = re.findall(date_any, joined)
        if all_dates:
            data["Ablaufdatum"] = _norm_date(all_dates[-1])
    if ausweisnr: data["Ausweisnummer"] = ausweisnr.group(1)
    if staats:    data["Staatsangehörigkeit"] = staats.group(1).capitalize()
    if ort:       data["Ausstellungsort"]     = ort.group(0).capitalize()

    return data


def process_personalausweis(img_path: str):
    if not os.path.exists(img_path):
        raise FileNotFoundError(img_path)

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Bild konnte nicht gelesen werden")

    ocr = get_ocr()
    t0 = time.time()
    results, _ = ocr(img)
    dt = time.time() - t0

    if not results:
        return {"texts": [], "fields": {}, "runtime": dt}

    texts = [r[1] for r in results if r and len(r) > 1]
    fields = extract_fields(texts)

    return {
        "texts": texts,
        "fields": fields,
        "runtime": round(dt, 3)
    }

# ==================== Foto-ROI: deterministisch + Face-Fallback ===============

def crop_passfoto_roi_from_card(card_bgr: np.ndarray) -> np.ndarray:
    """
    Schneidet die Passfoto-Zone aus einer bereits auf ID-1 (Vorderseite) gecroppten Karte.
    Annahmen:
      - Bild zeigt die Karten-Vorderseite ungefähr gerade (keine starke Perspektive).
      - Foto liegt links, vertikal etwa mittig.
    Maße relativ zur Karte (siehe Konstanten oben).
    """
    H, W = card_bgr.shape[:2]

    w = int(round(W_REL_PHOTO * W))
    h = int(round(H_REL_PHOTO * H))
    x = int(round(LEFT_REL      * W))
    y = int(round(TOP_REL       * H))

    # Begrenzen (falls Rundung minimal übersteht)
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    if x + w > W: w = W - x
    if y + h > H: h = H - y

    return card_bgr[y:y+h, x:x+w]


def crop_passfoto_with_face_fallback(card_bgr: np.ndarray) -> np.ndarray:
    """
    1) Starte mit deterministischer 35x45-ROI links anhand der bekannten Relationen.
    2) Falls ein Gesicht links erkannt wird, verschiebe ein 35x45-Fenster so,
       dass das Gesicht sauber zentriert ist (Größe bleibt 35x45-proportional).
    """
    H, W = card_bgr.shape[:2]
    roi = crop_passfoto_roi_from_card(card_bgr)

    try:
        gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5,
            minSize=(max(40, int(0.10 * W)), max(40, int(0.10 * H)))
        )
        if faces is None or len(faces) == 0:
            return roi

        # nur linke Kartenseite berücksichtigen (Foto-Bereich)
        faces_left = [(x, y, w, h) for (x, y, w, h) in faces if (x + w/2) < 0.55 * W]
        if not faces_left:
            return roi

        # größte Box nehmen
        fx, fy, fw, fh = max(faces_left, key=lambda f: f[2]*f[3])

        # Ziel-Rahmen = 35x45-Proportion, um das Gesicht herum
        target_ar = W_REL_PHOTO / H_REL_PHOTO  # 35/45
        target_h = int(round(1.6 * fh))        # etwas Luft über/unter dem Gesicht
        target_w = int(round(target_h * target_ar))

        cx = fx + fw // 2
        cy = fy + int(0.55 * fh)               # minimal unter Mitte (mehr Kinn)

        x1 = int(round(cx - target_w / 2))
        y1 = int(round(cy - target_h / 2))
        x2 = x1 + target_w
        y2 = y1 + target_h

        # Begrenzen auf Kartenfläche
        if x1 < 0: x2 -= x1; x1 = 0
        if y1 < 0: y2 -= y1; y1 = 0
        if x2 > W: x1 -= (x2 - W); x2 = W
        if y2 > H: y1 -= (y2 - H); y2 = H

        # Box wieder auf genaues 35x45-Fenster „snappen“
        h = max(1, y2 - y1)
        w = int(round(h * target_ar))
        x1 = max(0, min(x1, W - w))
        y1 = max(0, min(y1, H - h))
        return card_bgr[y1:y1+h, x1:x1+w]

    except Exception:
        # bei jedem Fehler beim Erkennen einfach deterministische ROI nehmen
        return roi

# ============================ WebSocket-Wrapper ================================

class personalausweis_ocr:
    """
    Wrapper-Klasse, die die erwartete API bereitstellt:
    - extract_fields(bgr_image) -> (fields: Dict, face_b64: str)
    Nutzt intern RapidOCR und die vorhandene Feldextraktion.
    """

    def __init__(self):
        self._ocr = get_ocr()

    def extract_fields(self, bgr_image: np.ndarray):
        if bgr_image is None or not hasattr(bgr_image, "shape"):
            raise ValueError("invalid_image")

        # OCR ausführen
        t0 = time.time()
        results, _ = self._ocr(bgr_image)
        _ = time.time() - t0  # Laufzeit optional

        texts = [r[1] for r in (results or []) if r and len(r) > 1]
        fields = extract_fields(texts)

        # Auf Frontend-IDs mappen (snake_case, siehe frontend/index.html)
        fields_ui = {
            "nachname": fields.get("Nachname"),
            "vornamen": fields.get("Vorname"),
            "geburtsdatum": fields.get("Geburtsdatum"),
            "geburtsort": fields.get("Ausstellungsort"),
            "ausweisnummer": fields.get("Ausweisnummer"),
            "gueltig_bis": fields.get("Ablaufdatum"),
            "staatsangehoerigkeit": fields.get("Staatsangehörigkeit"),
        }

        # --- Foto exakt croppen (deterministisch + Face-Fallback) -------------
        face = crop_passfoto_with_face_fallback(bgr_image)
        if face is None or face.size == 0:
            face = bgr_image  # äußerst unwahrscheinlicher Fallback

        ok, buf = cv2.imencode(".jpg", face)
        face_b64 = ""
        if ok:
            face_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

        return fields_ui, face_b64


if __name__ == "__main__":
    # Lokaler Test
    test_path = "backend/ocr/test_images/test_text.jpg"
    res = process_personalausweis(test_path)
    print("⏱ Dauer:", res["runtime"], "s")
    print("✅ Erkannte Texte:", len(res["texts"]))
    print("📋 Extrahierte Felder:")
    for k, v in res["fields"].items():
        print(f"  {k}: {v}")
