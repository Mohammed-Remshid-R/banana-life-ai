import { useRef, useState, useEffect, useCallback } from "react";
import { Camera, X, RotateCcw, Zap, ZapOff } from "lucide-react";

export default function WebcamModal({ onCapture, onClose }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const mountedRef = useRef(true);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState(null);
  const [captured, setCaptured] = useState(null);
  const [facingMode, setFacingMode] = useState("environment");
  const [torchOn, setTorchOn] = useState(false);
  const [torchSupported, setTorchSupported] = useState(false);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, []);

  const startCamera = useCallback(async (facing, torch) => {
    stopStream();
    setReady(false);

    try {
      const constraints = {
        video: {
          facingMode: facing,
          width: { ideal: 1920 },
          height: { ideal: 1080 },
          advanced: torch ? [{ torch: true }] : []
        },
        audio: false
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);

      if (!mountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      streamRef.current = stream;

      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        try {
          await video.play();
        } catch (playErr) {
          if (playErr.name !== "AbortError") {
            throw playErr;
          }
        }
      }

      // Check if torch is supported on this track
      const track = stream.getVideoTracks()[0];
      const capabilities = track.getCapabilities ? track.getCapabilities() : {};
      setTorchSupported(Boolean(capabilities.torch));

      if (mountedRef.current) {
        setReady(true);
        setError(null);
      }
    } catch (err) {
      if (!mountedRef.current) return;
      console.error("Camera error:", err);
      setError(
        err.name === "NotAllowedError"
          ? "Camera access denied. Please allow camera permissions."
          : err.name === "NotFoundError"
            ? "No camera found on this device."
            : `Camera error: ${err.message}`
      );
    }
  }, [stopStream]);

  const toggleTorch = useCallback(async () => {
    const track = streamRef.current?.getVideoTracks()[0];
    if (!track) return;

    const newTorch = !torchOn;
    try {
      await track.applyConstraints({
        advanced: [{ torch: newTorch }]
      });
      setTorchOn(newTorch);
    } catch (err) {
      console.warn("Torch not supported:", err);
      setTorchSupported(false);
    }
  }, [torchOn]);

  useEffect(() => {
    mountedRef.current = true;
    startCamera(facingMode, false);

    return () => {
      mountedRef.current = false;
      stopStream();
    };
  }, [facingMode, startCamera, stopStream]);

  useEffect(() => {
    setTorchOn(false);
  }, [facingMode]);

  const handleCapture = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
    setCaptured(dataUrl);
  }, []);

  const handleConfirm = useCallback(() => {
    if (!captured) return;

    fetch(captured)
      .then((res) => res.blob())
      .then((blob) => {
        const file = new File([blob], "camera_photo.jpg", {
          type: "image/jpeg",
          lastModified: Date.now()
        });
        onCapture(file);
        onClose();
      });
  }, [captured, onCapture, onClose]);

  const handleRetake = useCallback(() => {
    setCaptured(null);
  }, []);

  const handleSwitchCamera = useCallback(() => {
    setFacingMode((prev) =>
      prev === "environment" ? "user" : "environment"
    );
  }, []);

  const handleClose = useCallback(() => {
    mountedRef.current = false;
    stopStream();
    onClose();
  }, [stopStream, onClose]);

  return (
    <div className="webcam-overlay" onClick={handleClose}>
      <div className="webcam-modal" onClick={(e) => e.stopPropagation()}>
        <div className="webcam-header">
          <h3>Take Photo</h3>
          <button className="webcam-close" onClick={handleClose}>
            <X size={20} />
          </button>
        </div>

        <div className="webcam-body">
          {error && (
            <div className="webcam-error">
              <p>{error}</p>
            </div>
          )}

          {!error && !captured && (
            <>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="webcam-video"
              />
              <canvas ref={canvasRef} className="webcam-canvas" />

              {torchSupported && (
                <button
                  className={`webcam-torch ${torchOn ? "active" : ""}`}
                  onClick={toggleTorch}
                  title={torchOn ? "Turn off flash" : "Turn on flash"}
                >
                  {torchOn ? <Zap size={20} /> : <ZapOff size={20} />}
                </button>
              )}
            </>
          )}

          {captured && (
            <img src={captured} alt="Captured" className="webcam-preview-img" />
          )}
        </div>

        <div className="webcam-footer">
          {!captured && !error && (
            <>
              <button
                className="webcam-switch"
                onClick={handleSwitchCamera}
                title="Switch camera"
              >
                <RotateCcw size={20} />
              </button>

              <button
                className="webcam-capture-btn"
                onClick={handleCapture}
                disabled={!ready}
              >
                <Camera size={24} />
              </button>

              <div style={{ width: 40 }} />
            </>
          )}

          {captured && (
            <>
              <button className="webcam-retake" onClick={handleRetake}>
                <RotateCcw size={16} />
                Retake
              </button>
              <button className="webcam-use" onClick={handleConfirm}>
                Use Photo
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
