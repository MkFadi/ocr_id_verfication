import re, cv2, os, time, base64, unicodedata
import numpy as np
from typing import List, Dict, Tuple, Optional
from rapidocr_onnxruntime import RapidOCR

# ID card layout constants (ISO/IEC 7810 ID-1)
W_REL_PHOTO = (35.0 + 10.0) / 85.6   # Photo + margin width ratio
H_REL_PHOTO = 45.0 / 54.0            # Photo height ratio
TOP_REL = 4.5 / 54.0                 # Top margin ratio
LEFT_REL_MM = 6.5                    # Left margin in mm
LEFT_REL = LEFT_REL_MM / 85.6        # Left margin ratio

# OCR singleton
_rapidocr = None

def get_ocr():
    """Initialize RapidOCR once."""
    global _rapidocr
    if _rapidocr is None:
        print("📘 Initialisiere RapidOCR...")
        _rapidocr = RapidOCR()
    return _rapidocr

# Regex patterns for field extraction
DATE_RE = re.compile(r"\b([0-3]?\d)[./-]([01]?\d)[./-](\d{2,4})\b")
ID_RE = re.compile(r"\b[A-Z0-9]{8,12}\b")

# Header text to ignore
HEADER_TRASH = (
    "BUNDESREPUBLIK", "DEUTSCHLAND", "PERSONALAUSWEIS", "IDENTITY",
    "CARTE", "FEDERAL", "REPUBLIQUE", "ALLEMAGNE", "EUROPEAN", "UNION"
)

# Label keywords for field recognition
LABEL_KEYWORDS = tuple(kw.lower() for kw in [
    "[a] name", "[a]name", "[a] name/surname", "[a]",
    "[b] geburtsname", "[b] name at birth", "[b]",
    "vornamen", "given names", "prénoms", "prenoms",
    "geburtstag", "date of birth", "date de naissance",
    "staatsangehorigkeit", "staatsangehörigkeit", "nationality", "nationalite",
    "geburtsort", "place of birth", "lieu de naissance",
    "gültig bis", "gueltig bis", "date of expiry", "date d'expiration",
])

# Akzeptierte Werte für Staatsangehörigkeit (kannst du erweitern)
NAT_VALUES = ("DEUTSCH", "GERMAN", "ALLEMAND", "DEUTSCHE", "DEUTSCHER")

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’","'").replace("`","'")
    return " ".join(s.strip().split())

def _strip_ab_prefix(t: str) -> str:
    """Entfernt führendes [a] / [b] aus einer Zeile."""
    return re.sub(r"^\s*\[[abAB]\]\s*", "", t).strip()

def _is_headerish(t: str) -> bool:
    up = t.upper()
    hits = sum(1 for h in HEADER_TRASH if h in up)
    return hits >= 2

def _is_label_line(t: str) -> bool:
    low = t.lower()
    return any(k in low for k in LABEL_KEYWORDS)

def _is_date_line(t: str) -> bool:
    return DATE_RE.search(t) is not None

def _next_value(lines: List[Dict], i: int, max_jump: int = 4, validator=None) -> Tuple[Optional[str], float, int]:
    """
    Sucht nach einem Label (bei Index i) die nächste passende Wert-Zeile.
    - überspringt weitere Labels, Kopfzeilen und leere Zeilen
    - 'validator' ist eine Funktion text->bool, die bestimmt, ob der Text zum Feld passt
    """
    j = i + 1
    while j < len(lines) and j <= i + max_jump:
        t = _norm(lines[j]["text"])
        if not t or _is_headerish(t) or _is_label_line(t):
            j += 1; continue
        if validator and not validator(t):
            j += 1; continue
        return t, float(lines[j]["score"]), j
    return None, 0.0, i

def _find_by_label(lines: List[Dict], keywords: Tuple[str, ...]) -> List[int]:
    idxs = []
    for i, ln in enumerate(lines):
        t = _norm(ln["text"]).lower()
        for k in keywords:
            if k in t:
                idxs.append(i); break
    return idxs

def _norm_date(groups: Tuple[str, str, str]) -> str:
    d, m, y = groups
    d = int(d); m = int(m)
    if len(y) == 2:
        y = ('20' + y) if int(y) < 50 else ('19' + y)
    return f"{d:02d}.{m:02d}.{y}"

def extract_fields(ocr_input) -> Dict:
    """
    Robustere Extraktion nach deutscher Perso-Struktur.

    Akzeptiert entweder:
      - List[str] (nur Texte) ODER
      - RapidOCR-Ergebnisliste [(points, text, score), ...]

    Rückgabe-Felder:
      Nachname, Geburtsname (optional), Vorname, Geburtsdatum,
      Geburtsort, Ablaufdatum, Ausweisnummer, Staatsangehörigkeit
    """
    # --- Einheitliches Zeilenformat bauen
    lines_raw: List[Dict] = []
    if ocr_input and isinstance(ocr_input[0], str):
        for t in ocr_input:
            lines_raw.append({"text": t, "score": 0.0})
    else:
        for r in (ocr_input or []):
            # r = (points, text, score)
            if not r or len(r) < 3:
                continue
            lines_raw.append({"text": r[1], "score": float(r[2])})

    # --- Kopf/Müll entfernen, Reihenfolge beibehalten
    lines: List[Dict] = []
    for ln in lines_raw:
        t = _norm(ln["text"])
        if not t:
            continue
        if _is_headerish(t):
            continue
        lines.append({"text": t, "score": ln["score"]})

    fields = {
        "Nachname": None,
        "Geburtsname": None,       # optional
        "Vorname": None,
        "Geburtsdatum": None,
        "Geburtsort": None,
        "Ablaufdatum": None,
        "Ausweisnummer": None,
        "Staatsangehörigkeit": None,
    }

    # 1) Ausweisnummer – früh suchen (oft oben rechts)
    for ln in lines[:6]:
        m = ID_RE.search(ln["text"])
        if m:
            cand = m.group(0)
            if cand not in ("PERSONAL", "AUSWEIS"):
                fields["Ausweisnummer"] = cand
                break
    if not fields["Ausweisnummer"]:
        for ln in lines:
            m = ID_RE.search(ln["text"])
            if m:
                cand = m.group(0)
                if len(cand) >= 8:
                    fields["Ausweisnummer"] = cand
                    break

    # 2) Label-Positionen
    idx_a = _find_by_label(lines, ("[a] name", "[a]name", "[a] name/surname", "[a]"))
    idx_b = _find_by_label(lines, ("[b] geburtsname", "[b] name at birth", "[b]"))
    idx_v = _find_by_label(lines, ("vornamen", "given names", "prénoms", "prenoms"))
    idx_dob = _find_by_label(lines, ("geburtstag", "date of birth", "date de naissance"))
    idx_nat = _find_by_label(lines, ("staatsangehorigkeit", "staatsangehörigkeit", "nationality", "nationalite"))
    idx_pob = _find_by_label(lines, ("geburtsort", "place of birth", "lieu de naissance"))
    idx_exp = _find_by_label(lines, ("gültig bis", "gueltig bis", "date of expiry", "date d'expiration"))

    # 3) Direkt-Detection: Inline-Zeilen "[a]MUSTERMANN" / "[b]GABLER"
    for ln in lines:
        t = _norm(ln["text"])
        m_a = re.match(r"^\s*\[a\]\s*([A-ZÄÖÜß\-]{2,30})\W*$", t)
        m_b = re.match(r"^\s*\[b\]\s*([A-ZÄÖÜß\-]{2,30})\W*$", t)
        if m_a and not fields["Nachname"]:
            fields["Nachname"] = m_a.group(1).upper()
        if m_b and not fields["Geburtsname"]:
            fields["Geburtsname"] = m_b.group(1).upper()

    # 4) Werte nach Labels (mit Validatoren)
    is_name_upper = lambda s: s.replace("-", "").isalpha() and s.upper() == s and len(s) <= 30
    is_firstname  = lambda s: bool(re.match(r"^[A-ZÄÖÜ][a-zA-ZÄÖÜäöüß\-]{1,30}$", s))
    is_nat_value  = lambda s: (s.upper() in NAT_VALUES) and not _is_date_line(s)

    if idx_a and not fields["Nachname"]:
        val, _, _ = _next_value(lines, idx_a[0], validator=is_name_upper)
        if val: fields["Nachname"] = _strip_ab_prefix(val).upper()

    if idx_b and not fields["Geburtsname"]:
        val, _, _ = _next_value(lines, idx_b[0], validator=is_name_upper)
        if val: fields["Geburtsname"] = _strip_ab_prefix(val).upper()

    if idx_v:
        val, _, _ = _next_value(lines, idx_v[0], validator=is_firstname)
        if val: fields["Vorname"] = val.title()

    if idx_dob:
        val, _, _ = _next_value(lines, idx_dob[0], validator=lambda s: _is_date_line(s))
        if val:
            m = DATE_RE.search(val)
            if m: fields["Geburtsdatum"] = _norm_date(m.groups())

    if idx_nat:
        # Akzeptiert nur sinnvolle Nationalitätswerte, ignoriert Datum/Labels
        val, _, _ = _next_value(lines, idx_nat[0], validator=is_nat_value)
        if val: fields["Staatsangehörigkeit"] = val.capitalize()

    if idx_pob:
        # keine Datum-/Label-Zeilen; typischerweise UPPER (Stadt)
        val, _, _ = _next_value(lines, idx_pob[0], validator=lambda s: not _is_date_line(s) and not _is_label_line(s))
        if val: fields["Geburtsort"] = _strip_ab_prefix(val).upper()

    if idx_exp:
        val, _, _ = _next_value(lines, idx_exp[0], validator=lambda s: _is_date_line(s))
        if val:
            m = DATE_RE.search(val)
            if m: fields["Ablaufdatum"] = _norm_date(m.groups())

    # 5) Fallbacks (wenn Labels fehlen)
    if not fields["Geburtsdatum"]:
        for ln in lines:
            m = DATE_RE.search(ln["text"])
            if m:
                fields["Geburtsdatum"] = _norm_date(m.groups()); break

    if not fields["Ablaufdatum"]:
        dates = []
        for ln in lines:
            for m in DATE_RE.finditer(ln["text"]):
                dates.append(_norm_date(m.groups()))
        if dates:
            fields["Ablaufdatum"] = dates[-1]  # letztes Datum ≈ Expiry

    # 6) Heuristik NUR für Nachname/Vorname (Geburtsname NICHT heuristisch ableiten)
    if not fields["Nachname"] or not fields["Vorname"]:
        for ln in lines:
            t = _strip_ab_prefix(ln["text"])
            if not fields["Nachname"] and is_name_upper(t):
                fields["Nachname"] = t.upper(); continue
            if not fields["Vorname"] and is_firstname(t):
                fields["Vorname"] = t.title()

    # Wenn Geburtsname identisch mit Vorname (durch OCR-Verwechslung), verwerfen
    if fields["Geburtsname"] and fields["Vorname"] and fields["Geburtsname"].upper() == fields["Vorname"].upper():
        fields["Geburtsname"] = None

    # 7) finale Säuberung gegen versehentlich mitgeschleppte Präfixe
    if fields["Nachname"]:
        fields["Nachname"] = _strip_ab_prefix(fields["Nachname"]).upper()
    if fields["Geburtsname"]:
        fields["Geburtsname"] = _strip_ab_prefix(fields["Geburtsname"]).upper()

    return fields


# =============================================================================
#  Hilfsfunktionen: Foto-ROI (deterministisch + Face-Fallback)
# =============================================================================

def crop_passfoto_roi_from_card(card_bgr: np.ndarray) -> np.ndarray:
    """
    Schneidet die Passfoto-Zone anhand der bekannten Relationen.
    Annahme: Karte ist bereits auf Vorderseite gecroppt/rectified.
    """
    H, W = card_bgr.shape[:2]
    w = int(round(W_REL_PHOTO * W))
    h = int(round(H_REL_PHOTO * H))
    x = int(round(LEFT_REL * W))
    y = int(round(TOP_REL * H))

    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    if x + w > W: w = W - x
    if y + h > H: h = H - y

    return card_bgr[y:y+h, x:x+w]

def crop_passfoto_with_face_fallback(card_bgr: np.ndarray) -> np.ndarray:
    """
    1) Deterministische 35x45-ROI links.
    2) Wenn ein Gesicht links erkannt wird, 35x45-Fenster um das Gesicht legen.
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

        faces_left = [(x, y, w, h) for (x, y, w, h) in faces if (x + w/2) < 0.55 * W]
        if not faces_left:
            return roi

        fx, fy, fw, fh = max(faces_left, key=lambda f: f[2]*f[3])

        target_ar = W_REL_PHOTO / H_REL_PHOTO  # 35/45
        target_h = int(round(1.6 * fh))        # etwas Luft oben/unten
        target_w = int(round(target_h * target_ar))

        cx = fx + fw // 2
        cy = fy + int(0.55 * fh)               # etwas unter der Mitte

        x1 = int(round(cx - target_w / 2))
        y1 = int(round(cy - target_h / 2))
        x2 = x1 + target_w
        y2 = y1 + target_h

        if x1 < 0: x2 -= x1; x1 = 0
        if y1 < 0: y2 -= y1; y1 = 0
        if x2 > W: x1 -= (x2 - W); x2 = W
        if y2 > H: y1 -= (y2 - H); y2 = H

        h = max(1, y2 - y1)
        w = int(round(h * target_ar))
        x1 = max(0, min(x1, W - w))
        y1 = max(0, min(y1, H - h))
        return card_bgr[y1:y1+h, x1:x1+w]

    except Exception:
        return roi


# =============================================================================
#  High-Level: Prozess und WebSocket-Wrapper
# =============================================================================

def process_personalausweis(img_path: str):
    """
    Lokaler Test-Helper: Bildpfad → OCR → Felder.
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(img_path)

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Bild konnte nicht gelesen werden")

    ocr = get_ocr()
    t0 = time.time()
    results, _ = ocr(img)  # RapidOCR -> [(pts, text, score), ...]
    dt = time.time() - t0

    if not results:
        return {"texts": [], "fields": {}, "runtime": dt}

    fields = extract_fields(results)
    texts = [r[1] for r in results if r and len(r) > 1]

    return {
        "texts": texts,
        "fields": fields,
        "runtime": round(dt, 3)
    }


class personalausweis_ocr:
    """
    Wrapper-Klasse für den bestehenden Codepfad:
    - extract_fields(bgr_image) -> (fields_ui: Dict, face_b64: str)
    Nutzt RapidOCR + obige Feldextraktion.
    """

    def __init__(self):
        self._ocr = get_ocr()

    def extract_fields(self, bgr_image: np.ndarray):
        if bgr_image is None or not hasattr(bgr_image, "shape"):
            raise ValueError("invalid_image")

        # OCR
        _t0 = time.time()
        results, _ = self._ocr(bgr_image)  # [(pts, text, score), ...]
        _ = time.time() - _t0

        # Strukturierte Felder
        fields_struct = extract_fields(results)

        # Mapping für Frontend-Keys (snake_case)
        fields_ui = {
            "nachname": fields_struct.get("Nachname"),
            "geburtsname": fields_struct.get("Geburtsname"),   # NEU
            "vornamen": fields_struct.get("Vorname"),
            "geburtsdatum": fields_struct.get("Geburtsdatum"),
            "geburtsort": fields_struct.get("Geburtsort"),
            "ausweisnummer": fields_struct.get("Ausweisnummer"),
            "gueltig_bis": fields_struct.get("Ablaufdatum"),
            "staatsangehoerigkeit": fields_struct.get("Staatsangehörigkeit"),
        }

        # Passfoto croppen (deterministisch + Face-Fallback)
        face = crop_passfoto_with_face_fallback(bgr_image)
        if face is None or face.size == 0:
            face = bgr_image

        ok, buf = cv2.imencode(".jpg", face)
        face_b64 = ""
        if ok:
            face_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

        return fields_ui, face_b64


# =============================================================================
#  Manuelle Schnellprüfung
# =============================================================================
if __name__ == "__main__":
    # Beispielaufruf: Pfad anpassen
    test_path = "backend/ocr/test_images/test_text.jpg"
    if os.path.exists(test_path):
        res = process_personalausweis(test_path)
        print("⏱ Dauer:", res["runtime"], "s")
        print("✅ Erkannte Texte:", len(res["texts"]))
        print("📋 Extrahierte Felder:")
        for k, v in res["fields"].items():
            print(f"  {k}: {v}")
    else:
        print("⚠️ Testbild nicht gefunden:", test_path)
