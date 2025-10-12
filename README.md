# OCR ID Verification (macOS)

Komplettes Demo‑System zur Verifikation deutscher Personalausweise (ID‑1): Live‑Webcam im Browser, WebSocket‑Verarbeitung im FastAPI‑Backend, OCR der Ausweisdaten, Gesichtserkennung mit InsightFace, Hologramm‑Heuristik und Foto‑Crop.

Hinweis: Projekt wurde auf macOS (Apple Silicon) entwickelt und getestet.

## Inhalt
- Architektur & Features
- Setup (macOS, Python venv)
- Abhängigkeiten & Versionen
- Starten (Frontend/Backend)
- WebSocket‑Nachrichtenformate
- Troubleshooting (häufige macOS‑Fallen)

## Architektur & Features
- **Frontend** (Vanilla JS): Webcam, ID‑Overlay im exakten ID‑1‑Verhältnis (85.6×54 mm), Raster, Live‑Qualitätsfeedback, OCR‑Start, Gesichtserkennung
- **Backend** (FastAPI + WebSocket):
  - **Qualitätsprüfung** (OpenCV): Schärfe, Helligkeit, Kontrast, Bewegungsunschärfe
  - **OCR**: RapidOCR (default, schnell auf macOS) mit Feldextraktion
  - **Gesichtserkennung**: InsightFace für Auto-Enrollment vom Passfoto + Live-Vergleich
  - **Hologramm‑Heuristik**: Verbesserte Erkennung mit mehreren Cues (XOR, HSV, Optical Flow), aber noch experimentell ⚠️
  - Statisches Serving der Frontend‑Dateien

## Systemvoraussetzungen
- macOS 13+ (Apple Silicon M1/M2/M3 oder Intel)
- Python 3.11
- Xcode Command Line Tools (für einige Wheels/Abhängigkeiten)

## Setup (macOS)
### 1) Projekt klonen und Backend‑venv anlegen
```bash
git clone https://github.com/MkFadi/ocr_id_verfication.git
cd ocr_id_verfication/backend
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

### 2) Python‑Abhängigkeiten installieren
```bash
pip install -r requirements.txt
```

Die `requirements.txt` enthält getestete macOS-Versionen:
- **fastapi==0.115.0**, uvicorn[standard]==0.30.6
- **opencv-python==4.10.0.84**, numpy==1.26.4
- **rapidocr-onnxruntime==1.3.17** (Standard-OCR, schnell)
- **insightface==0.7.3** (Gesichtserkennung)
- **onnxruntime-silicon==1.16.3** (für Apple Silicon M1/M2/M3)

**Wichtig für Intel-Macs:**  
Falls du einen Intel-Mac nutzt, ändere in `requirements.txt` vor Installation:
```
onnxruntime-silicon==1.16.3  →  onnxruntime==1.16.3
```

**Optional: PaddleOCR statt RapidOCR**  
Falls du PaddleOCR bevorzugst (langsamer, aber manchmal genauer):
```bash
pip install paddlepaddle==2.6.1 paddleocr==2.7.0.3
# Hinweis: PaddleOCR zieht viele Abhängigkeiten und kann auf macOS instabil sein
```

## Starten
### Backend (Uvicorn)
Im Ordner `backend`:
```bash
cd ocr_id_verfication/backend
source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Oder aus Projekt‑Root:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend öffnen
Browser → `http://localhost:8000`

### Buttons im UI
- **Webcam starten**: Zugriff auf Kamera
- **Live‑Qualität starten**: sendet periodisch Live‑Frames; es erscheinen `quality_update` Werte
- **Frame senden (Dokument)**: sendet einen Frame zur OCR → `ocr_result`
- **Live-Gesicht vergleichen**: startet Face-Verifikation nach Auto-Enrollment
- **Hologramm prüfen**: ⚠️ Erkennung implementiert, aber noch nicht zuverlässig (experimentell)

## WebSocket‑Nachrichtenformate
### Client → Server
```json
{
  "type": "image",
  "data": "data:image/jpeg;base64,...",
  "timestamp": 1690000000000,
  "metadata": {
    "captureMode": "document" | "document_live" | "face_enroll" | "face_live" | "hologram_live"
  }
}
```

### Server → Client
- `quality_update`: { score, ema, issues, is_stable, ... }
- `ocr_result`: { fields, photo, id_full_b64, quality, nextStep }
- `face_enroll_ok`: { status, ... }
- `face_update`: { similarity, threshold, frames_ok, frames_needed, ... }
- `face_result`: { decision: "APPROVE" | "REJECT", similarity, threshold }
- `hologram_update`: { progress, changes, xor_ratio, hsv_shift, ... }
- `hologram_result`: { status: "success", message }
- `error`: { error, message? }

## Features im Detail

### Gesichtserkennung (InsightFace)
- **Auto-Enrollment**: Nach OCR wird das Passfoto automatisch als Referenz gesetzt
- **Live-Vergleich**: Webcam-Stream wird mit Referenz verglichen (3 Frames nötig)
- **Performance**: ~2-3 Sekunden für Verifikation
- **Sharpness-Check**: min_sharp=50.0 (akzeptiert auch leicht unscharfe Frames)
- **Debug-Modus**: Speichert Enrollment- und Live-Frames in `frontend/debug_face/`

### OCR‑Felder & Foto
Der Backend‑Wrapper liefert Felder passend zu den Input‑IDs im Frontend:
`nachname, vornamen, geburtsdatum, geburtsort, ausweisnummer, gueltig_bis, staatsangehoerigkeit`.
Das Ausweisfoto wird heuristisch links aus dem Bild gecroppt.

## Troubleshooting (macOS)

### 1) Port 8000 belegt
```bash
lsof -ti:8000 | xargs kill -9 2>/dev/null && echo "✅ Port 8000 frei"
```

### 2) Strg+C stoppt nicht
- Auf Uvicorn per CLI starten (wie oben), nicht `uvicorn.run()` aus Python
- WebSocket‑Schleifen fangen `asyncio.CancelledError` ab; notfalls Prozess per `kill -2` beenden

### 3) OpenCV/NumPy Konflikte
- Halte dich an `opencv-python==4.10.0.84`, `numpy==1.26.4`
- Falls mehrere OpenCV-Versionen installiert sind:
```bash
pip uninstall opencv-python opencv-contrib-python opencv-python-headless -y
pip install opencv-python==4.10.0.84
```

### 4) InsightFace Model Download
Beim ersten Start lädt InsightFace automatisch Modelle nach `~/.insightface/models/`. Falls Fehler:
```bash
# Prüfe ob Ordner existiert
ls ~/.insightface/models/buffalo_l/
# Falls leer, lade manuell oder prüfe Internetverbindung
```

### 5) Browser-Cache-Probleme
Falls JavaScript-Änderungen nicht laden:
- **macOS Chrome/Safari**: `Cmd + Shift + R` (Hard Reload)
- Oder Developer Tools (F12) → Rechtsklick Reload → "Empty Cache and Hard Reload"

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
  main.py                      # FastAPI Entry Point
  web_socket/handlers.py       # WebSocket + REST Handler
  face_verification/
    face_verify.py             # InsightFace Integration
    test_face_verify.py        # Standalone Test Script
  ocr/
    personalausweis_ocr.py     # OCR Wrapper (RapidOCR/PaddleOCR)
    quality_checker.py         # Bildqualitätsprüfung
    hologram_detector.py       # Hologramm-Erkennung (WIP)
    quick_ocr_test.py          # Standalone OCR Test
  requirements.txt             # Python Dependencies
frontend/
  index.html                   # Haupt-UI
  css/styles.css               # Styling
  js/
    main.js                    # Main Logic + Event Handlers
    webcam.js                  # Webcam Capture
    websocket.js               # WebSocket Communication
```

## Bekannte Probleme
- ⚠️ **Hologramm-Erkennung**: Erkennung implementiert, aber noch nicht zuverlässig (experimentell) - kann zu False Positives führen oder echte Hologramme nicht erkennen
- ℹ️ **Multiple OpenCV Versionen**: Einige Dependencies ziehen unterschiedliche OpenCV-Versionen, siehe Troubleshooting

## Performance
- **OCR**: ~1-2 Sekunden
- **Face Enrollment**: ~200-300ms
- **Face Verification**: ~2-3 Sekunden (3 Frames @ 350ms)
- **Gesamter Workflow**: ~5-8 Sekunden (Webcam → OCR → Face-Verifizierung)

## Lizenz / Datenschutz
Nur Demo/POC. Bitte keine echten personenbezogenen Daten dauerhaft speichern. Teste mit Dummy‑Dokumenten.

## Version History
- **v0.3.0** (2025-01-13): Hologramm-Erkennung verbessert, Code-Cleanup, Debug Kommentare entfernt
- **v0.2.0** (2025-01-09): Face Verification mit InsightFace integriert
- **v0.1.0**: Initial Release mit OCR + Hologramm-Basis
