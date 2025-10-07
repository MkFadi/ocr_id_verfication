// frontend/js/websocket.js
let ws;

export function establishWebSocket(url, onMessage, onOpen, onError, onClose) {
  ws = new WebSocket(url);
  ws.onopen    = () => onOpen?.();
  ws.onmessage = e => { try { onMessage?.(JSON.parse(e.data)); } catch (err) { console.error(err); } };
  ws.onerror   = e => onError?.(e);
  ws.onclose   = () => onClose?.();
  return ws;
}

/** Sendet einen Frame im neuen Schema, das dein Backend erwartet. 
 *  mode:
 *   - "document_live"  → Live-Qualität
 *   - "document"       → Einmaliger Scan (OCR)
 */
export function sendImageFrame(base64, captureMode = "document") {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({
    type: "image",
    data: base64,
    timestamp: Date.now(),
    metadata: { captureMode }
  }));
}

// optional: ping zum Verbindungscheck
export function ping() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "ping" }));
  }
}