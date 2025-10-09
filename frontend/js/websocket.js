// frontend/js/websocket.js
let ws;

export function establishWebSocket(url, onMessage, onOpen, onError, onClose) {
  ws = new WebSocket(url);
  ws.onopen    = () => { console.log("[WS] open", url); onOpen?.(); };
  ws.onmessage = e => { try { const m = JSON.parse(e.data); console.log("[WS] <-", m.type); onMessage?.(m); } catch (err) { console.error("[WS] parse error", err); } };
  ws.onerror   = e => { console.error("[WS] error", e); onError?.(e); };
  ws.onclose   = () => { console.log("[WS] close"); onClose?.(); };
  return ws;
}

/** Sendet einen Frame im neuen Schema, das dein Backend erwartet. 
 *  mode:
 *   - "document_live"  → Live-Qualität
 *   - "document"       → Einmaliger Scan (OCR)
 */
export function sendImageFrame(base64, captureMode = "document") {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const payload = {
    type: "image",
    data: base64,
    timestamp: Date.now(),
    metadata: { captureMode }
  };
  console.log("[WS] -> image", captureMode, base64 ? base64.length : 0);
  ws.send(JSON.stringify(payload));
}

// Convenience: send typed modes for face
export function sendFaceEnroll(base64){
  return sendImageFrame(base64, "face_enroll");
}

export function sendFaceLive(base64){
  return sendImageFrame(base64, "face_live");
}

// optional: ping zum Verbindungscheck
export function ping() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "ping" }));
  }
}

// Generic message sender
export function sendWsMessage(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    console.log("[WS] -> message", msg.type);
    ws.send(JSON.stringify(msg));
  }
}