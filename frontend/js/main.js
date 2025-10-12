import { initWebcam, captureFrameAsBase64, triggerAutoFocus } from "./webcam.js";
import { establishWebSocket, sendImageFrame, sendFaceEnroll, sendFaceLive, sendWsMessage } from "./websocket.js";

const $ = (sel) => document.querySelector(sel);

const video = $("#cam");
const statusText = $("#status-text");
const qualityEl = $("#quality");
const issuesEl = $("#issues");
const instrEl = $("#instruction");
const progressEl = $("#progress");
const idPhoto = $("#id-photo");

const overlay = $("#id-card-guide");
const overlayWrap = $("#id-overlay");
const videoWrap = document.querySelector(".video-wrap");

const btnStart = $("#btn-start");
const btnScan = $("#btn-scan");
const btnLive = $("#btn-live");
const btnStop = $("#btn-stop");
const btnHoloStart = $("#btn-holo-start");
const btnHoloStop = $("#btn-holo-stop");
const btnFaceLive = $("#btn-face-live");
const btnFaceStop = $("#btn-face-stop");
const btnScanFlash = $("#btn-scan-flash");
const btnScanNoFlash = $("#btn-scan-no-flash");

const holoProg = $("#holo-progress");
const holoStatus = $("#holo-status");
const debugInfo = $("#debug-info");
const faceSimEl = $("#face-sim");
const faceThEl = $("#face-th");
const faceStatusEl = $("#face-status");
const flashStatusEl = $("#flash-status");

let ws;
let isStarting = false;
let liveTimer = null;
let isLive = false;
let isScanning = false;
let holoTimer = null;
let isHolo = false;
let faceTimer = null;
let flashEnabled = false;
const isWsOpen = () => ws && ws.readyState === WebSocket.OPEN;

const setStatus = (t) => { if (statusText) statusText.textContent = t; };
const setQuality = (q) => { if (qualityEl) qualityEl.textContent = (q ?? "–"); };
const setIssues = (arr) => { if (issuesEl) issuesEl.textContent = Array.isArray(arr) ? arr.join(", ") : "–"; };

const setFlashStatus = (enabled) => {
  flashEnabled = enabled;
  if (flashStatusEl) {
    flashStatusEl.textContent = enabled ? "An" : "Aus";
    flashStatusEl.style.color = enabled ? "#00e676" : "#ff6b35";
  }
};

const setInstr = (t) => { if (instrEl) instrEl.textContent = t; };
const setHoloProgress = (p) => { if (holoProg) holoProg.value = Math.max(0, Math.min(1, p ?? 0)); };
const setHoloStatus = (t) => { if (holoStatus) holoStatus.textContent = t; };
const setDebug = (t) => { if (debugInfo) debugInfo.textContent = t; };

let dbgEl = null;
function showDebugBox(rect) {
  if (!videoWrap) return;
  if (!dbgEl) {
    dbgEl = document.createElement("div");
    dbgEl.style.position = "absolute";
    dbgEl.style.border = "2px solid red";
    dbgEl.style.pointerEvents = "none";
    dbgEl.style.zIndex = "10";
    videoWrap.appendChild(dbgEl);
  }
  const vrect = video.getBoundingClientRect();
  dbgEl.style.left = (rect.leftPx + vrect.left - vrect.left) + "px";
  dbgEl.style.top = (rect.topPx + vrect.top - vrect.top) + "px";
  dbgEl.style.width = rect.widthPx + "px";
  dbgEl.style.height = rect.heightPx + "px";
}

function onMessage(msg){
  if (msg.type === "quality_update") {
    const d = msg.data || {};
    setStatus(d.is_stable ? "stabil" : "instabil");
    const q = Number((d.ema ?? d.score) || 0);
    setQuality(q.toFixed(2));
    setIssues(d.issues || []);
    if (progressEl) progressEl.value = Math.min(1, q);
    return;
  }

  if (msg.type === "verification_status") {
    const d = msg.data || {};
    setStatus(d.status || "–");
    setQuality(d.quality ?? "–");
    setIssues(d.issues || []);
    isScanning = false;
    return;
  }

  if (msg.type === "ocr_result") {
    const d = msg.data || {};
    setStatus("OCR success");
    setQuality(d.quality ?? "–");
    setIssues([]);
    const f = d.fields || {};
    Object.keys(f).forEach(k => { const el = $("#"+k); if (el) el.value = f[k]; });
    if (d.photo && idPhoto) idPhoto.src = d.photo;
    setInstr("OCR fertig. Jetzt Hologramm prüfen.");
    isScanning = false;
    
    // AUTO-ENROLL mit dem vollen ID-Crop (nicht dem kleinen Passfoto)
    if (d.id_full_b64 && isWsOpen()) {
      console.log("[Face] Auto-Enroll mit vollem ID-Crop, Größe:", d.id_full_b64.length);
      sendFaceEnroll(d.id_full_b64);
      faceStatusEl && (faceStatusEl.textContent = "Auto-Enroll läuft…");
    }
    return;
  }

  if (msg.type === "hologram_update") {
    const d = msg.data || {};
    setHoloProgress(d.progress ?? 0);
    setHoloStatus(`${d.changes ?? 0}/${d.needed ?? 5}`);

    // Sehr einfache Anzeige
    setDebug(`${d.changes ?? 0}/${d.needed ?? 5}`);
    return;
  }

  if (msg.type === "hologram_result") {
    const d = msg.data || {};
    stopHologram();
    setHoloProgress(1);
    setHoloStatus(d.message || "Hologramm erkannt");
    setInstr("Hologramm OK. (Weiter mit Face-Match)");
    setDebug?.("DONE");
    return;
  }

  if (msg.type === "error") {
    setStatus("error");
    setIssues([msg.data?.error || "unknown_error"]);
    isScanning = false;
    setDebug?.(`ERROR: ${msg.data?.error || "unknown"}`);
    return;
  }

  if (msg.type === "pong") return;

    // ==== FACE WS ====
  if (msg.type === "config") {
    // face threshold anzeigen, wenn vorhanden
    if (msg.data?.face_match_min != null) {
      faceThEl.textContent = Number(msg.data.face_match_min).toFixed(3);
    }
  }

  if (msg.type === "face_enroll_ok") {
    faceStatusEl.textContent = "Referenz gesetzt";
    return;
  }

  if (msg.type === "face_update") {
    const d = msg.data || {};
    if (typeof d.threshold === "number") faceThEl.textContent = d.threshold.toFixed(3);
    if (d.ok && typeof d.similarity === "number") {
      faceSimEl.textContent = d.similarity.toFixed(3);
      faceStatusEl.textContent = `Frames: ${d.frames_ok}/${d.frames_needed}`;
    } else {
      faceStatusEl.textContent = d.reason || "…";
    }
    return;
  }

  if (msg.type === "face_result") {
    const d = msg.data || {};
    faceSimEl.textContent = (d.similarity ?? 0).toFixed(3);
    if (d.decision === "APPROVE") {
      faceStatusEl.textContent = "✅ Verifiziert";
    } else {
      faceStatusEl.textContent = "❌ Nicht verifiziert";
    }
    // Automatisch stoppen nach finalem Ergebnis
    stopFace();
    
    // Button wieder aktivieren für erneuten Versuch
    if (btnFaceLive) {
      btnFaceLive.disabled = false;
      btnFaceLive.textContent = "Live-Gesicht erneut versuchen";
    }
    return;
  }

  if (msg.type === "face_error") {
    faceStatusEl.textContent = `Fehler: ${msg.data?.error || "unbekannt"}`;
    return;
  }

  }



async function start(){
  try {
    if (isStarting) return;
    if (isWsOpen()) { setStatus("verbunden"); return; }

    isStarting = true;
    setStatus("öffne Kamera…");
    await initWebcam(video);

    ws = establishWebSocket(
      "ws://localhost:8000/ws",
      onMessage,
      () => { setStatus("verbunden"); isStarting = false; setInstr("Bereit für Live oder Scan."); },
      (e) => { console.error(e); setStatus("ws_error"); isStarting = false; },
      () => {
        setStatus("ws_closed");
        stopLive();
        stopHologram();
        isLive = false;
        isScanning = false;
        isHolo = false;
        ws = null;
      }
    );
  } catch (e) {
    console.error(e);
    setStatus(`Kamera-Fehler: ${e.name || "unknown"}`);
    setIssues([e.message || String(e)]);
    isStarting = false;
  }
}

function startLive(intervalMs = 400){
  if (!isWsOpen()) { setStatus("Keine Verbindung!"); return; }
  if (isLive) return;
  if (liveTimer) clearInterval(liveTimer);

  isLive = true;
  liveTimer = setInterval(() => {
    const b64 = captureFrameAsBase64(video, 0.8); // GANZES Bild (nur Qualität)
    sendImageFrame(b64, "document_live");
  }, intervalMs);
}

function stopLive(){
  if (liveTimer){ clearInterval(liveTimer); liveTimer = null; }
  isLive = false;
}

// Hologramm Live
async function startHologram(intervalMs = 220){
  if (!isWsOpen()) { await start(); if (!isWsOpen()) { setStatus("Keine Verbindung!"); return; } }
  if (isHolo) return;
  if (holoTimer) clearInterval(holoTimer);
  if (isLive) stopLive();
  isScanning = false;

  sendImageFrame("data:,", "hologram_reset");
  setHoloProgress(0);
  setHoloStatus("Reset gesendet – starte…");
  setDebug("reset→live…");
  setInstr("Kippe den Ausweis langsam (links↔rechts, leicht auf/ab).");

  isHolo = true;
  holoTimer = setInterval(() => {
    const b64 = captureFrameAsBase64(video, 0.85);
    sendImageFrame(b64, "hologram_live");
  }, intervalMs);
}

function stopHologram(){
  if (holoTimer) { clearInterval(holoTimer); holoTimer = null; }
  isHolo = false;
}

// EXAKTER Raster-Crop
async function captureIdCrop() {
  if (!video.videoWidth || !video.videoHeight) {
    throw new Error('Video noch nicht bereit');
  }

  // 1) Bezugsfläche: das echte VIDEO
  const vRect  = video.getBoundingClientRect();

  // 2) INNENKANTE des grünen Rahmens ermitteln
  //    -> wir nehmen das <rect> im SVG und korrigieren um stroke/2
  const cardRectEl = document.querySelector('#id-card-guide rect'); // das grüne Außenrechteck
  if (!cardRectEl) throw new Error('card rect not found');
  const cardBox = cardRectEl.getBoundingClientRect();
  const stroke  = parseFloat(cardRectEl.getAttribute('stroke-width') || '0');
  const half    = stroke / 2;

  // sichtbare Innenfläche (ohne den halben Strich außenrum)
  const ovLeft  = cardBox.left + half;
  const ovTop   = cardBox.top  + half;
  const ovWidth = cardBox.width  - stroke;
  const ovHeight= cardBox.height - stroke;

  // 3) native Videoauflösung
  const vidW = video.videoWidth;
  const vidH = video.videoHeight;

  // 4) object-fit: contain → gezeichnete Videofläche + Letterbox
  const dispW = vRect.width;
  const dispH = vRect.height;
  const scale = Math.min(dispW / vidW, dispH / vidH);
  const drawW = vidW * scale;
  const drawH = vidH * scale;
  const padX  = (dispW - drawW) / 2;
  const padY  = (dispH - drawH) / 2;

  // 5) Overlay-Innenfläche → relativ zur gezeichneten Videofläche
  const relLeft = (ovLeft  - vRect.left - padX) / drawW;
  const relTop  = (ovTop   - vRect.top  - padY) / drawH;
  const relW    = ovWidth  / drawW;
  const relH    = ovHeight / drawH;

  // 6) In echte Videopixel (clampen) und croppen
  const sx = Math.max(0, relLeft * vidW);
  const sy = Math.max(0, relTop  * vidH);
  const sw = Math.min(vidW - sx, relW * vidW);
  const sh = Math.min(vidH - sy, relH * vidH);

  const canvas = document.createElement('canvas');
  canvas.width  = Math.round(sw);
  canvas.height = Math.round(sh);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);

  // (optional) Debug-Box exakt auf Innenkante legen
  showDebugBox({
    leftPx:  (relLeft * drawW) + padX,
    topPx:   (relTop  * drawH) + padY,
    widthPx:  relW * drawW,
    heightPx: relH * drawH
  });

  const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.95));
  return { blob, canvas, rect: { sx, sy, sw, sh } };
}

// Buttons
btnStart    ?.addEventListener("click", () => { start(); });
btnLive     ?.addEventListener("click", () => { startLive(400); });
btnStop     ?.addEventListener("click", () => { stopLive(); });
btnHoloStart?.addEventListener("click", () => { startHologram(220); });
btnHoloStop ?.addEventListener("click", () => { stopHologram(); });

// Gemeinsame Funktion für beide Scan-Buttons
async function sendDocumentFrame(withFlash = false) {
  try {
    if (isLive) stopLive(); // Qualität-Stream beenden, damit nur 1 Frame unterwegs ist
    if (!isWsOpen()) await start();

    // Auto-Focus triggern (hilft bei vielen Webcams)
    await triggerAutoFocus(video);

    // Kurz warten, damit Kamera fokussieren kann
    await new Promise(r => setTimeout(r, 300));

    // Screen-Flash beim Foto (länger für besseres Bild)
    let flash = null;
    if (withFlash) {
      flash = document.createElement('div');
      flash.style.cssText = `
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        background: white;
        z-index: 9999;
        pointer-events: none;
      `;
      document.body.appendChild(flash);

      // Flash für 2 Sekunden (bessere Bilder)
      setTimeout(() => {
        if (flash && flash.parentNode) {
          document.body.removeChild(flash);
        }
      }, 1700); // 2 Sekunden statt 150ms
    }

    // Foto während Flash aufnehmen (bessere Beleuchtung)
    if (withFlash) {
      setStatus("⚡ Flash aktiv - Foto wird aufgenommen...");
    } else {
      setStatus("📸 Foto wird aufgenommen...");
    }

    const { blob, canvas } = await captureIdCrop();

    // an dein Backend (OCR) schicken – NUR der Crop!
    const b64 = canvas.toDataURL('image/jpeg', 0.9);
    sendImageFrame(b64, "document");
    setStatus("✅ Ausschnitt gesendet!");

    // Optional: Sofort-Download des Crops (zum Gegenchecken)
    // const a = document.createElement('a');
    // a.href = URL.createObjectURL(blob);
    // a.download = 'id-crop.jpg';
    // a.click();
  } catch (e) {
    console.error(e);
    alert('Konnte Ausschnitt nicht erfassen: ' + (e.message || e));
  }
}

// FRAME SENDEN MIT FLASH
btnScanFlash?.addEventListener('click', async () => {
  setFlashStatus(true);
  await sendDocumentFrame(true);
});

// FRAME SENDEN OHNE FLASH
btnScanNoFlash?.addEventListener('click', async () => {
  setFlashStatus(false);
  await sendDocumentFrame(false);
});

// FACE: Enroll automatisch nach OCR, dann Live-Vergleich

function stopFace() {
  if (faceTimer) {
    clearInterval(faceTimer);
    faceTimer = null;
  }
}

btnFaceLive?.addEventListener("click", () => {
  if (!isWsOpen()) { alert("Keine Verbindung."); return; }
  if (faceTimer) return; // bereits gestartet
  
  // Button während des Scans deaktivieren
  if (btnFaceLive) {
    btnFaceLive.disabled = true;
    btnFaceLive.textContent = "Scannen läuft…";
  }
  
  // Status zurücksetzen
  faceStatusEl.textContent = "Live-Vergleich läuft…";
  faceSimEl.textContent = "–";
  
  // Backend informieren: Reset für neuen Versuch
  sendWsMessage({ type: "face_reset" });
  
  faceTimer = setInterval(() => {
    const b64 = captureFrameAsBase64(video, 0.9);
    // nutzt dasselbe Webcam-Fenster
    sendFaceLive(b64);
  }, 350);  // ~2.9 Frames pro Sekunde
});

btnFaceStop?.addEventListener("click", () => {
  stopFace();
  faceStatusEl.textContent = "Gestoppt";
  
  // Button wieder aktivieren
  if (btnFaceLive) {
    btnFaceLive.disabled = false;
    btnFaceLive.textContent = "Live-Gesicht vergleichen";
  }
});

// Optional: auto-start webcam on load
// start();

setFlashStatus(false);
