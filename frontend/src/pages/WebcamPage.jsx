import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, ShieldCheck } from "lucide-react";
import { predictImage } from "../api/client";
import DisclaimerBanner from "../components/DisclaimerBanner";
import ProbabilityChart from "../components/ProbabilityChart";
import { EMOTION_STYLES, formatEmotionLabel } from "../constants/emotions";

export default function WebcamPage() {
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const intervalRef = useRef(null);
  const inFlightRef = useRef(false);

  const [isStreaming, setIsStreaming] = useState(false);
  const [intervalMs, setIntervalMs] = useState(750);
  const [error, setError] = useState("");
  const [latestResult, setLatestResult] = useState(null);

  const stopWebcam = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    const overlay = overlayCanvasRef.current;
    if (overlay) {
      const ctx = overlay.getContext("2d");
      ctx?.clearRect(0, 0, overlay.width, overlay.height);
    }
    inFlightRef.current = false;
    setIsStreaming(false);
  }, []);

  useEffect(() => {
    return () => {
      stopWebcam();
    };
  }, [stopWebcam]);

  const drawOverlayBoxes = (faces, sourceWidth, sourceHeight) => {
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const displayWidth = video.clientWidth || sourceWidth;
    const displayHeight = video.clientHeight || sourceHeight;
    canvas.width = displayWidth;
    canvas.height = displayHeight;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, displayWidth, displayHeight);

    if (!faces || faces.length === 0 || !sourceWidth || !sourceHeight) return;

    const scaleX = displayWidth / sourceWidth;
    const scaleY = displayHeight / sourceHeight;

    faces.forEach((face) => {
      const { x, y, width, height } = face.bounding_box;
      const dx = x * scaleX;
      const dy = y * scaleY;
      const dw = width * scaleX;
      const dh = height * scaleY;
      const color = EMOTION_STYLES[face.predicted_emotion]?.color || "#10b981";

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(dx, dy, dw, dh);

      const label = `${formatEmotionLabel(face.predicted_emotion)} ${(face.confidence * 100).toFixed(0)}%`;
      ctx.font = "600 13px Inter, system-ui, sans-serif";
      const textWidth = ctx.measureText(label).width + 12;
      const labelY = Math.max(22, dy);
      ctx.fillStyle = color;
      ctx.fillRect(dx, labelY - 22, textWidth, 22);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, dx + 6, labelY - 6);
    });
  };

  const captureAndPredict = useCallback(async () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || inFlightRef.current) return;

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return;

    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement("canvas");
    }
    const captureCanvas = captureCanvasRef.current;
    captureCanvas.width = vw;
    captureCanvas.height = vh;
    const ctx = captureCanvas.getContext("2d");
    ctx.drawImage(video, 0, 0, vw, vh);

    inFlightRef.current = true;
    try {
      const blob = await new Promise((resolve) =>
        captureCanvas.toBlob(resolve, "image/jpeg", 0.85)
      );
      if (!blob) return;

      const data = await predictImage(blob, {
        assumeCroppedFace: false,
        includeVisuals: false,
        includeGradcam: false,
      });
      setLatestResult(data);
      setError("");
      drawOverlayBoxes(data.faces, data.image_size?.width || vw, data.image_size?.height || vh);
    } catch (err) {
      setError(err.message || "Webcam frame prediction failed.");
    } finally {
      inFlightRef.current = false;
    }
  }, []);

  const startWebcam = async () => {
    setError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Webcam API is unavailable in this browser or context.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setIsStreaming(true);
    } catch (err) {
      setError(
        err.name === "NotAllowedError"
          ? "Camera permission denied. Please grant camera access in your browser."
          : `Unable to start webcam: ${err.message}`
      );
    }
  };

  useEffect(() => {
    if (!isStreaming) return undefined;
    if (intervalRef.current) clearInterval(intervalRef.current);
    intervalRef.current = setInterval(() => {
      captureAndPredict();
    }, intervalMs);
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [isStreaming, intervalMs, captureAndPredict]);

  const primaryFace = latestResult?.faces?.[0] || null;

  return (
    <div className="space-y-8 animate-fade-in">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-7">
        <div className="lg:col-span-7 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-white">
                Real-Time Webcam Expression Detection
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Single in-flight request lock prevents queue buildup on CPU inference.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <select
                value={intervalMs}
                onChange={(e) => setIntervalMs(Number(e.target.value))}
                aria-label="Capture interval"
                className="text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-2"
              >
                <option value={500}>Every 500 ms</option>
                <option value={750}>Every 750 ms</option>
                <option value={1200}>Every 1200 ms</option>
              </select>

              {!isStreaming ? (
                <button
                  type="button"
                  onClick={startWebcam}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700 transition-colors"
                >
                  <Camera className="w-4 h-4" />
                  Start Webcam
                </button>
              ) : (
                <button
                  type="button"
                  onClick={stopWebcam}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-red-600 text-white text-xs font-semibold hover:bg-red-700 transition-colors"
                >
                  <CameraOff className="w-4 h-4" />
                  Stop Webcam
                </button>
              )}
            </div>
          </div>

          <div className="relative rounded-xl overflow-hidden bg-slate-950 aspect-video flex items-center justify-center border border-slate-800">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`w-full h-full object-contain ${isStreaming ? "block" : "hidden"}`}
            />
            <canvas
              ref={overlayCanvasRef}
              className="absolute inset-0 w-full h-full pointer-events-none"
            />
            {!isStreaming && (
              <div className="text-center p-6 space-y-2">
                <Camera className="w-10 h-10 mx-auto text-slate-500" />
                <p className="text-sm text-slate-300 font-medium">Camera is stopped</p>
                <p className="text-xs text-slate-500">
                  Click &ldquo;Start Webcam&rdquo; to begin real-time expression classification.
                </p>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 text-xs text-emerald-700 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-900 rounded-xl px-3 py-2">
            <ShieldCheck className="w-4 h-4 shrink-0" />
            <span>Privacy: Webcam frames are processed transiently in memory and never stored.</span>
          </div>

          {error && (
            <div className="p-3 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800 text-xs text-red-700 dark:text-red-300">
              {error}
            </div>
          )}
        </div>

        <div className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-6">
          <h3 className="text-base font-semibold text-slate-900 dark:text-white">
            Live Prediction Output
          </h3>

          {!isStreaming ? (
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Start the webcam to stream live prediction probabilities.
            </p>
          ) : !latestResult ? (
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Waiting for first analyzed camera frame...
            </p>
          ) : latestResult.face_count === 0 ? (
            <div className="p-4 rounded-xl bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-900 text-xs text-amber-800 dark:text-amber-200">
              No face detected in the current frame. Face the camera directly with good lighting.
            </div>
          ) : (
            primaryFace && (
              <div className="space-y-4">
                <div className="flex items-baseline justify-between">
                  <div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">
                      Detected Faces: {latestResult.face_count} &bull; Primary Face
                    </p>
                    <p className="text-2xl font-bold text-slate-900 dark:text-white mt-1">
                      {formatEmotionLabel(primaryFace.predicted_emotion)}
                    </p>
                  </div>
                  <span className="text-2xl font-bold text-indigo-600 dark:text-indigo-400 tabular-nums">
                    {(primaryFace.confidence * 100).toFixed(1)}%
                  </span>
                </div>

                <ProbabilityChart probabilities={primaryFace.probabilities} height={250} />
              </div>
            )
          )}

          <DisclaimerBanner />
        </div>
      </div>
    </div>
  );
}
