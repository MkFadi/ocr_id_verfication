import cv2, numpy as np
import base64 

from backend.ocr.preprocess import (
    percentile_fusion,
    detect_card_quad,
    rectify_id_card,
    retinex_fast,
)

def preprocess_for_ocr(bgr):
    """Entzerren (falls erkennbar), schärfen, Kontrast anheben, binarisieren."""
    img = bgr.copy()

    # a) leichte Rauschminderung, Schärfen
    img = cv2.bilateralFilter(img, 7, 50, 50)
    sharp = cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img,(0,0), 1.2), -0.5, 0)

    # b) optional: Dokument-Entzerrung (größtes Viereck)
    warped_candidate = try_warp_card(sharp)
    if warped_candidate is not None:
        print(f"🧭 warp: applied, shape={warped_candidate.shape}")
    else:
        print("🧭 warp: skipped")
    warped = warped_candidate if warped_candidate is not None else sharp

    # c) Graustufen + CLAHE (lokaler Kontrast)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(gray)

    # d) adaptive Threshold (robust gegen Schatten)
    bin_img = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 35, 15)

    # e) kleine Artefakte entfernen
    bin_img = cv2.medianBlur(bin_img, 3)

    # f) Upscale hilft OCR
    bin_img = cv2.resize(bin_img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    print(f"🧪 preprocess: gray={gray.shape}, bin={bin_img.shape}")
    return bin_img

def try_warp_card(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5,5), 0)
    edges = cv2.Canny(g, 60, 150)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02*peri, True)
    if len(approx) != 4:  # kein sauberes Viereck
        return None
    pts = approx.reshape(4,2).astype(np.float32)

    # Punkte sortieren: tl, tr, br, bl
    s = pts.sum(axis=1); diff = np.diff(pts, axis=1)
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(diff)], pts[np.argmax(diff)]
    src = np.array([tl,tr,br,bl], dtype=np.float32)

    # Zielgröße im Kartenverhältnis ~1.42 (Breite/Höhe)
    widthA = np.linalg.norm(br-bl); widthB = np.linalg.norm(tr-tl)
    heightA = np.linalg.norm(tr-br); heightB = np.linalg.norm(tl-bl)
    W = int(max(widthA, widthB)); H = int(max(heightA, heightB))
    if W < 200 or H < 120: return None

    # auf fixes Verhältnis normalisieren
    H = int(W / 1.42)
    dst = np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(bgr, M, (W, H))
    return warped

