export async function initWebcam(videoEl) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: 1280 },
      height: { ideal: 720 },
      // Auto-Focus aktivieren (funktioniert bei vielen Webcams)
      focusMode: { ideal: "continuous" },
      // Bessere Bildqualität
      aspectRatio: { ideal: 16/9 }
    },
    audio: false
  });
  videoEl.srcObject = stream;
  await videoEl.play();
  // Auf Metadaten warten (sichere videoWidth/Height)
  await new Promise(res => {
    if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) return res();
    videoEl.onloadedmetadata = () => res();
  });
  return stream;
}

// Nimmt den ganzen Frame als JPEG (Base64)
export function captureFrameAsBase64(videoEl, quality = 0.85) {
  const c = document.createElement("canvas");
  c.width = videoEl.videoWidth || 640;
  c.height = videoEl.videoHeight || 360;
  const ctx = c.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", quality);
}

// Trigger Auto-Focus (funktioniert bei einigen Webcams)
export async function triggerAutoFocus(videoEl) {
  const stream = videoEl.srcObject;
  if (!stream) return;

  const tracks = stream.getVideoTracks();
  if (tracks.length === 0) return;

  const track = tracks[0];
  const capabilities = track.getCapabilities ? track.getCapabilities() : {};
  
  // Wenn Kamera fokussieren kann, trigger es
  if (capabilities.focusMode && capabilities.focusMode.includes('continuous')) {
    try {
      await track.applyConstraints({
        advanced: [{ focusMode: 'continuous' }]
      });
      console.log('✅ Auto-Focus getriggert');
    } catch (e) {
      console.warn('⚠️ Focus-Trigger fehlgeschlagen:', e);
    }
  }
}
