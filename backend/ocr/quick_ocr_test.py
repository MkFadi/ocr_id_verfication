# backend/ocr/quick_ocr_test.py
import os, sys, time, cv2
from rapidocr_onnxruntime import RapidOCR

from paddleocr import PaddleOCR

from pathlib import Path
BASE = Path(__file__).resolve().parent
# --- Apple Silicon: Threads hoch (M2 Pro hat reichlich Kerne) ---
# experimentiere mit 6–8; 8 ist oft gut, >8 bringt selten mehr
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["VECLIB_MAXIMUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"
os.environ["FLAGS_use_mkldnn"] = "0"   # MKLDNN auf macOS eher bremsend/instabil

LONG_SIDE = 1152            # 1024–1280 ist gut; 1152 = sweet spot (Speed/Recall)
TEXT_ROI_LEFT_CROP = 0.35   # linke 35% abschneiden (dort sitzt beim Perso das Foto)
REC_BATCH = 16              # 12–16 ist gut
CPU_THREADS = 8             # korreliert mit obigen Env-Variablen

def resize_long(bgr, long=LONG_SIDE):
    h, w = bgr.shape[:2]
    m = max(h, w)
    if m > long:
        s = long / float(m)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return bgr

def crop_text_roi(bgr, left_crop_ratio=TEXT_ROI_LEFT_CROP):
    h, w = bgr.shape[:2]
    x1 = int(left_crop_ratio * w)
    return bgr[:, x1:w]  # rechte Seite: dort steht der Text

def main():
    path_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test_images/test_text.jpg")
    # Pfad absolut machen relativ zum Skriptordner
    if not path_arg.is_absolute():
        path_arg = (BASE / path_arg).resolve()
    print(f"🖼️ Nutze: {path_arg}")
    if not path_arg.exists():
        print(f"❌ Datei existiert nicht: {path_arg}")
        return
    img = cv2.imread(str(path_arg))
    if img is None:
        print(f"❌ Konnte Bild nicht lesen: {path_arg}")
        return

    print(f"🖼️ Bildgröße: {img.shape}")
    ocr = RapidOCR()  # nutzt automatisch CoreML / Accelerate auf Apple Silicon

    t0 = time.time()
    res, _ = ocr(img)
    t1 = time.time()
    print(f"⏱ RapidOCR: {(t1 - t0):.3f}s")

    if not res:
        print("⚠️ Keine Texte erkannt.")
        return

    print("✅ Erkannte Zeilen:")
    for i, line in enumerate(res[:20], 1):
        text, score = line[1], line[2]
        print(f"{i:02d}. {text} (score={score:.3f})")

if __name__ == "__main__":
    main()
