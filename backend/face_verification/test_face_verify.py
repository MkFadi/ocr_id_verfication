import argparse
import time
from typing import Optional, Tuple, List
import cv2
import numpy as np
from numpy.linalg import norm
from insightface.app import FaceAnalysis

# ---------- Utility ----------
def open_camera(idx: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    # AVFoundation ist auf macOS am stabilsten/schnellsten
    cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)

    # bevorzugtes Pixelformat: MJPG -> oft höhere FPS
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    # Puffer klein halten, damit Frames nicht „alt“ sind
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    # Wunsch-Settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS,         fps)

    # Tatsächlich gesetzte Werte auslesen & loggen
    act_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    act_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    act_fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((fourcc >> 8*i) & 0xFF) for i in range(4)])
    print(f"Camera: {act_w}x{act_h} @ {act_fps:.1f} FPS, FOURCC={fourcc_str}")

    return cap


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (norm(a) * norm(b) + 1e-8))

def variance_of_laplacian(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def detect_best_face_embedding(
    img_bgr: np.ndarray, app: FaceAnalysis, min_size: int
):
    """Findet größtes Gesicht; gibt (embedding, (x1,y1,x2,y2)) oder (None, None) zurück."""
    faces = app.get(img_bgr)
    if not faces:
        return None, None
    f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    x1, y1, x2, y2 = map(int, f.bbox)
    if max(x2 - x1, y2 - y1) < min_size:
        return None, None
    return f.normed_embedding, (x1, y1, x2, y2)

def build_app(model_name: str, det_size: Tuple[int, int]) -> FaceAnalysis:
    app = FaceAnalysis(name=model_name, providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=det_size)
    return app

def try_id_embedding(
    id_img: np.ndarray,
    attempts: List[Tuple[str, Tuple[int,int], int]],
):
    """
    Versucht mehrere (modell, det_size, min_size)-Kombis.
    Überspringt Modelle, die nicht korrekt initialisieren.
    """
    for model_name, det_size, min_size in attempts:
        try:
            app_try = build_app(model_name, det_size)
        except AssertionError:
            # Modell ohne 'detection' o.ä. – skip
            print(f"[skip] Modell '{model_name}' konnte nicht initialisiert werden (keine detection).")
            continue
        emb, box = detect_best_face_embedding(id_img, app_try, min_size=min_size)
        if emb is not None:
            return emb, box, model_name, det_size
    return None, None, None, None

def collect_live_embeddings(
    cap: cv2.VideoCapture,
    app: FaceAnalysis,
    target_n: int = 5,
    min_size: int = 120,
    min_sharp: float = 80.0,
    timeout_sec: int = 20,
) -> Optional[np.ndarray]:
    embs = []
    start = time.time()

    # Warmup
    for _ in range(3):
        cap.grab()
        ret, frame = cap.read()
        if not ret: break
        time.sleep(0.03)

    while len(embs) < target_n and (time.time() - start) < timeout_sec:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.03)
            continue
        time.sleep(0.02)

        frame_sm = frame
        color = (0, 0, 255); msg = "Kein Gesicht erkannt – näher/frontal/mehr Licht"
        emb, box = detect_best_face_embedding(frame, app, min_size=min_size)

        if box is not None and emb is not None:
            x1,y1,x2,y2 = box
            face = frame[y1:y2, x1:x2]
            if face is not None and face.size > 0:
                gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                sharp = variance_of_laplacian(gray)
                if sharp >= min_sharp:
                    embs.append(emb)
                    msg = f"Aufgenommen {len(embs)}/{target_n} (Var={sharp:.0f})"
                    color = (0,200,0)
                else:
                    msg = f"Unscharf (Var={sharp:.0f}) – ruhiger halten/mehr Licht"
                    color = (0,165,255)
                cv2.rectangle(frame_sm, (x1,y1), (x2,y2), color, 2)

        cv2.putText(frame_sm, msg, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame_sm, "ESC: Abbruch", (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)
        cv2.imshow("Live-Verifikation", frame_sm)
        if (cv2.waitKey(1) & 0xFF) == 27:
            break

    cv2.destroyWindow("Live-Verifikation")
    if not embs:
        return None
    emb_avg = np.mean(np.vstack(embs), axis=0)
    emb_avg = emb_avg / (norm(emb_avg) + 1e-8)
    return emb_avg

# ---------- Main ----------
def main():
    p = argparse.ArgumentParser(description="1:1 Face Verification (ID vs. Webcam)")
    p.add_argument("--id", required=True, help="Pfad zum Ausweisfoto (JPG/PNG)")
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--min_size", type=int, default=120)
    p.add_argument("--min_sharp", type=float, default=80.0)
    p.add_argument("--timeout", type=int, default=20)
    p.add_argument("--det", type=int, nargs=2, default=[800, 800])
    p.add_argument("--cam_w", type=int, default=1280, help="Kamera-Breite (z.B. 1280 oder 1920)")
    p.add_argument("--cam_h", type=int, default=720,  help="Kamera-Höhe (z.B. 720 oder 1080)")
    p.add_argument("--cam_fps", type=int, default=30, help="Ziel-FPS (z.B. 30 oder 60)")

    args = p.parse_args()

    # --- ID-Foto laden & vorverarbeiten ---
    id_img = cv2.imread(args.id)
    if id_img is None:
        raise SystemExit(f"Konnte Ausweisbild nicht laden: {args.id}")

    # Helligkeit/Kontrast (CLAHE in YCrCb) + Upscale (kleine Gesichter)
    ycrcb = cv2.cvtColor(id_img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    y_eq = clahe.apply(y)
    id_img = cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2BGR)
    id_img = cv2.convertScaleAbs(id_img, alpha=1.15, beta=15)
    id_img = cv2.resize(id_img, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)

    # Versuchsreihe: nur stabile Pakete; antelopev2 erstmal raus
    attempts = [
        ("buffalo_l", tuple(args.det), max(60, args.min_size-40)),
        ("buffalo_l", (1280,1280), 60),
        ("buffalo_l", (1600,1600), 50),
        ("buffalo_sc", (1280,1280), 50),
        ("buffalo_sc", (1600,1600), 40),
        # ("antelopev2", (1280,1280), 50),  # optional, kann AssertionError werfen
    ]

    id_emb, id_box, chosen_model, chosen_det = try_id_embedding(id_img, attempts)
    if id_emb is None:
        raise SystemExit("❌ Kein geeignetes Gesicht im Ausweisbild gefunden (auch nach Vorverarbeitung).")

    # Debug-Crop speichern
    x1,y1,x2,y2 = id_box
    cv2.imwrite("id_face_debug.jpg", id_img[y1:y2, x1:x2])
    print(f"✅ ID-Gesicht erkannt mit model='{chosen_model}', det_size={chosen_det}, box={id_box}")
    print("Ausweis-Gesicht gespeichert als id_face_debug.jpg")

    # --- Live-App mit gleichem Modell/Erkenner aufsetzen ---
    app_live = build_app(chosen_model, tuple(args.det))

    # Webcam öffnen
    cap = open_camera(args.camera, args.cam_w, args.cam_h, args.cam_fps)
    if not cap.isOpened():
        raise SystemExit("Webcam nicht verfügbar. Kamera-Rechte (macOS) prüfen.")

    print("Bitte frontal in die Kamera schauen. Wir sammeln mehrere scharfe Frames ...")
    live_emb = collect_live_embeddings(
        cap, app_live,
        target_n=args.frames,
        min_size=args.min_size,
        min_sharp=args.min_sharp,
        timeout_sec=args.timeout
    )
    cap.release()
    cv2.destroyAllWindows()

    if live_emb is None:
        raise SystemExit("Keine brauchbaren Live-Frames aufgenommen.")

    sim = cos_sim(id_emb, live_emb)
    print(f"Cosine-Similarity ({chosen_model}): {sim:.3f}")
    if sim >= args.threshold:
        print("✅ VERIFIZIERT: Live-Person entspricht dem Ausweisfoto.")
        raise SystemExit(0)
    else:
        print("❌ NICHT VERIFIZIERT: Ähnlichkeit unter Schwelle.")
        raise SystemExit(1)

if __name__ == "__main__":
    main()
