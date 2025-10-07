import { initWebcam, captureFrameAsBase64 } from "./webcam.js";
import { establishWebSocket, sendImageFrame } from "./websocket.js";

// DOM
const $ = (sel) => document.querySelector(sel);
const video      = $("#cam");
const statusText = $("#status-text");
const qualityEl  = $("#quality");
const issuesEl   = $("#issues");
const instrEl    = $("#instruction");
const progressEl = $("#progress");
const idPhoto    = $("#id-photo");
const btnStart = $("#btn-start");
const btnScan  = $("#btn-scan");
const btnLive  = $("#btn-live");
const btnStop  = $("#btn-stop");

// State
let ws;
let liveTimer = null;
let isStarting = false;
let isLive = false;
let isScanning = false;

function isWsOpen(){
  return ws && ws.readyState === WebSocket.OPEN;
}

// UI helpers
function setStatus(t){ statusText.textContent = t; }
function setQuality(q){ qualityEl.textContent = q ?? "–"; }
function setIssues(arr){ issuesEl.textContent = Array.isArray(arr) ? arr.join(", ") : "–"; }

// WS Handler
function onMessage(msg){
  if (msg.type === "quality_update") {
    const d = msg.data || {};
    setStatus(d.is_stable ? "stabil" : "instabil");
    setQuality((d.ema ?? d.score).toFixed(2));
    setIssues(d.issues || []);
    if (progressEl) progressEl.value = Math.min(1, (d.ema ?? d.score));
    return;
  }
  if (msg.type === "document_candidate" && msg.data?.ready_for_ocr) {
    instrEl.textContent = "Stabil erkannt – jetzt scannen";
    return;
  }
  if (msg.type === "verification_status") {
    const d = msg.data || {};
    setStatus(d.status || "–");
    setQuality(d.quality ?? "–");
    setIssues(d.issues || []);
    // ensure next scans are allowed even if backend didn't run OCR
    isScanning = false;
    return;
  }
  if (msg.type === "ocr_result") {
    const d = msg.data || {};
    setStatus(d.status || "–");
    setQuality(d.quality ?? "–");
    setIssues([]);
    const f = d.fields || {};
    Object.keys(f).forEach(k => { const el = $("#"+k); if (el) el.value = f[k]; });
    if (d.photo) idPhoto.src = d.photo;
    // allow next scans
    isScanning = false;
    return;
  }
  if (msg.type === "error") {
    setStatus("error");
    setIssues([msg.data?.error || "unknown_error"]);
    // unblock any pending scan
    isScanning = false;
  }
  
  if (msg.type === "pong") {
    console.log("[WS] pong", msg.data);
    return;
  }


}

// Start
async function start(){
  try {
    if (isStarting) return;
    // If already connected, just update status
    if (isWsOpen()) { setStatus("verbunden"); return; }
    isStarting = true;
    setStatus("öffne Kamera…");
    await initWebcam(video);
    ws = establishWebSocket(
      "ws://localhost:8000/ws",
      onMessage,
      () => { setStatus("verbunden"); isStarting = false; },
      () => { setStatus("ws_error"); isStarting = false; },
      () => { setStatus("ws_closed"); stopLive(); isLive = false; isScanning = false; ws = null; }
    );
  } catch (e) {
    console.error(e);
    setStatus(`Kamera-Fehler: ${e.name || "unknown"}`);
    setIssues([e.message || String(e)]);
    isStarting = false;
  }
}

// Live senden (ganzer Frame)
function startLive(intervalMs = 400){
  if (!isWsOpen()) { setStatus("Keine Verbindung!"); return; }
  if (isLive) return;
  if (liveTimer) clearInterval(liveTimer);
  isLive = true;
  liveTimer = setInterval(() => {
    const b64 = captureFrameAsBase64(video, 0.8);
    sendImageFrame(b64, "document_live");
  }, intervalMs);
}
function stopLive(){
  if (liveTimer){ clearInterval(liveTimer); liveTimer = null; }
  isLive = false;
}

// Buttons
btnStart?.addEventListener("click", start);
btnLive ?.addEventListener("click", () => startLive(400));
btnStop ?.addEventListener("click", () => stopLive());
btnScan ?.addEventListener("click", () => {
  if (!isWsOpen()) { setStatus("Keine Verbindung!"); return; }
  if (isScanning) { setStatus("busy…"); return; }
  isScanning = true;
  // optional: pausiert Live während des Scans
  if (isLive) stopLive();
  const b64 = captureFrameAsBase64(video, 0.9);
  sendImageFrame(b64, "document");
  setStatus("sende...");
  // Fallback: nach 8s wieder freigeben, falls keine Antwort kommt
  setTimeout(() => { if (isScanning) { isScanning = false; setStatus("bereit"); } }, 8000);
});
