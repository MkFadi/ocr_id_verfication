# OCR ID Verification (macOS)

Komplettes Demo‑System zur Verifikation deutscher Personalausweise (ID‑1): Live‑Webcam im Browser, WebSocket‑Verarbeitung im FastAPI‑Backend, OCR der Ausweisdaten, Hologramm‑Heuristik und Foto‑Crop.

Hinweis: Projekt wurde auf macOS (Apple Silicon) entwickelt und getestet.

## Inhalt
- Architektur & Features
- Setup (macOS, Python venv)
- Abhängigkeiten & Versionen (PaddleOCR/Alternativen)
- Starten (Frontend/Backend)
- WebSocket‑Nachrichtenformate
- Troubleshooting (häufige macOS‑Fallen)

## Architektur & Features
- Frontend (Vanilla JS): Webcam, ID‑Overlay im exakten ID‑1‑Verhältnis (85.6×54 mm), Raster, Live‑Qualitätsfeedback, OCR‑Start, Hologramm‑Test.
- Backend (FastAPI + WebSocket):
  - Qualitätsprüfung (OpenCV): Schärfe, Helligkeit, Kontrast, Bewegungsunschärfe
  - OCR: RapidOCR (default, schnell auf macOS) mit Feldextraktion; Wrapper kompatibel zu historischer PaddleOCR‑Nutzung
  - Hologramm‑Heuristik: Specular‑Änderungen, HSV‑Shift über mehrere Frames
  - Statisches Serving der Frontend‑Dateien

## Systemvoraussetzungen
- macOS 13+ (Apple Silicon oder Intel)
- Python 3.11
- Xcode Command Line Tools (für einige Wheels/Abhängigkeiten)

## Setup (macOS)
1) Projekt klonen und Backend‑venv anlegen
```bash
git clone https://github.com/MkFadi/ocr_id_verfication.git
cd ocr_id_verfication/backend
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

2) Python‑Abhängigkeiten installieren
```bash
pip install -r requirements.txt
```

Die `requirements.txt` enthält konservative, macOS‑erprobte Versionen, u. a.:
- fastapi==0.115.0, uvicorn[standard]==0.30.6
- opencv-python==4.6.0.66, numpy==1.26.4
- paddleocr==2.7.0.3 (optional, nur wenn benötigt)
- paddlepaddle==2.6.1 (CPU; nur falls PaddleOCR genutzt werden soll)
- Alternativ/Default: RapidOCR (onnxruntime)

RapidOCR wird direkt im Code genutzt (Modul `rapidocr_onnxruntime`). Für Apple Silicon ist `onnxruntime` CPU ausreichend; falls Versionen zicken, bitte:
```bash
pip install rapidocr-onnxruntime==1.3.17 onnxruntime==1.16.3
```

Optional: Falls PaddleOCR bevorzugt
```bash
pip install paddlepaddle==2.6.1 paddleocr==2.7.0.3
# Achtung: paddleocr zieht viele Extras (u. a. PyMuPDF). Auf macOS CPU kann das langsam/instabil sein.
```

## Gesichtserkennung (InsightFace) – macOS
Für Apple Silicon (M1/M2/M3):
```bash
pip install onnxruntime-silicon insightface opencv-python numpy
```

Für Intel‑Mac:
```bash
pip install onnxruntime insightface opencv-python numpy
```

## Starten
Backend (Uvicorn) – Variante A (im Ordner `backend`):
```bash
cd ocr_id_verfication/backend
source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Backend – Variante B (aus Projekt‑Root):
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Frontend öffnen: Browser → `http://localhost:8000`

Buttons im UI:
- Webcam starten: Zugriff auf Kamera
- Live‑Qualität starten: sendet periodisch Live‑Frames; es erscheinen `quality_update` Werte
- Frame senden (Dokument): sendet einen Frame zur OCR → `ocr_result`
- Hologramm prüfen: sendet `hologram_reset` und danach periodisch `hologram_live` bis `hologram_result`

## WebSocket‑Nachrichtenformate
Client → Server
```json
{
  "type": "image",
  "data": "data:image/jpeg;base64,...",
  "timestamp": 1690000000000,
  "metadata": { "captureMode": "document" | "document_live" | "hologram_reset" | "hologram_live" }
}
```

Server → Client
- `quality_update`: { score, ema, issues, is_stable, ... }
- `ocr_result`: { fields, photo, quality, nextStep }
- `hologram_update`: { progress, changes, xor_ratio, hsv_shift, ... }
- `hologram_result`: { status: "success", message }
- `error`: { error, message? }

## OCR‑Felder & Foto
Der Backend‑Wrapper liefert Felder passend zu den Input‑IDs im Frontend:
`nachname, vornamen, geburtsdatum, geburtsort, ausweisnummer, gueltig_bis, staatsangehoerigkeit`.
Das Ausweisfoto wird heuristisch links aus dem Bild gecroppt bzw. via Gesichtserkennung (Fallback‑ROI vorhanden).

## Troubleshooting (macOS)
1) Port belegt (8000):
```bash
kill -2 $(lsof -tiTCP:8000 -sTCP:LISTEN) 2>/dev/null || true
```

2) Strg+C stoppt nicht:
- Auf Uvicorn per CLI starten (wie oben), nicht `uvicorn.run()` aus Python.
- WebSocket‑Schleifen fangen `asyncio.CancelledError` ab; notfalls Prozess per `kill -2` beenden.

3) PaddleOCR/NumPy/OPENCV Konflikte:
- Halte dich an `opencv-python==4.6.0.66`, `numpy==1.26.4`.
- Für PaddleOCR: `paddlepaddle==2.6.1`, `paddleocr==2.7.0.3`.
- Falls PDF‑Extras unerwünscht sind: PaddleOCR vermeiden oder mit `--no-deps` installieren und benötigte Abhängigkeiten selektiv hinzufügen.

4) onnxruntime Provider‑Fehler (RapidOCR):
- Nutze `rapidocr-onnxruntime==1.3.17` und `onnxruntime==1.16.3`.
- Meldung zu „providers values must be strings …“ ist ein Fallback auf CPU; unkritisch, aber mit o. g. Versionen verschwindet sie.

5) Base64‑Reset (Hologramm):
- Der Reset sendet absichtlich `data:,` (leeres Bild). Decoder ist robust; falls trotzdem Fehler, Backend neu starten.

## Quick OCR Test (offline)
```bash
cd backend/ocr
source ../venv/bin/activate
python quick_ocr_test.py               # nutzt test_images/test_text.jpg
python quick_ocr_test.py /Pfad/zum/Bild.jpg
```

## Projektstruktur (Auszug)
```
backend/
  main.py
  web_socket/handlers.py
  ocr/
    personalausweis_ocr.py
    quality_checker.py
    hologram_detector.py
    quick_ocr_test.py
frontend/
  index.html, css/styles.css, js/*.js
```

## Lizenz / Datenschutz
Nur Demo/POC. Bitte keine echten personenbezogenen Daten dauerhaft speichern. Teste mit Dummy‑Dokumenten.

