import { useEffect, useRef, useState } from "react";
import { Eye, Image as ImageIcon, Loader2, Sparkles, Trash2, UploadCloud } from "lucide-react";
import { generateGradcam, predictImage } from "../api/client";
import DisclaimerBanner from "../components/DisclaimerBanner";
import ProbabilityChart from "../components/ProbabilityChart";
import { EMOTION_STYLES, formatEmotionLabel } from "../constants/emotions";

export default function PredictPage({ emotionsData }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [assumeCroppedFace, setAssumeCroppedFace] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [selectedFaceIdx, setSelectedFaceIdx] = useState(0);
  const [showAnnotated, setShowAnnotated] = useState(true);

  const [gradcamLoading, setGradcamLoading] = useState(false);
  const [gradcamResult, setGradcamResult] = useState(null);
  const [gradcamTargetEmotion, setGradcamTargetEmotion] = useState("");

  const fileInputRef = useRef(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelected = (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image file (JPG, PNG, WEBP, BMP).");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setGradcamResult(null);
    setError("");
    setSelectedFaceIdx(0);
  };

  const handleReset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setGradcamResult(null);
    setError("");
    setSelectedFaceIdx(0);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError("");
    setGradcamResult(null);
    try {
      const data = await predictImage(selectedFile, {
        assumeCroppedFace,
        includeVisuals: true,
        includeGradcam: true,
      });
      setResult(data);
      setSelectedFaceIdx(0);
    } catch (err) {
      setError(err.message || "Prediction failed. Please verify the backend is running.");
    } finally {
      setLoading(false);
    }
  };

  const handleRecomputeGradcam = async (targetEmotion) => {
    if (!selectedFile) return;
    setGradcamTargetEmotion(targetEmotion);
    setGradcamLoading(true);
    setError("");
    try {
      const data = await generateGradcam(selectedFile, {
        assumeCroppedFace,
        targetEmotion,
      });
      setGradcamResult(data);
    } catch (err) {
      setError(err.message || "Failed to generate Grad-CAM heatmap.");
    } finally {
      setGradcamLoading(false);
    }
  };

  const faces = result?.faces || [];
  const activeFace = faces[selectedFaceIdx] || null;
  const activeGradcam = gradcamResult?.faces?.[selectedFaceIdx] || activeFace?.gradcam || null;
  const emotionStyle = activeFace ? EMOTION_STYLES[activeFace.predicted_emotion] : null;
  const emotionsList = emotionsData?.emotions?.map((e) => e.name) || Object.keys(EMOTION_STYLES);

  return (
    <div className="space-y-8 animate-fade-in">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-7">
        {/* Upload & Preview Column */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-5">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-slate-900 dark:text-white">
              Upload Facial Image
            </h2>
            {selectedFile && (
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-red-500 transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear
              </button>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              handleFileSelected(e.dataTransfer.files?.[0]);
            }}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
            }}
            className={`cursor-pointer rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
              isDragging
                ? "border-indigo-500 bg-indigo-50 dark:bg-indigo-950/40"
                : "border-slate-300 dark:border-slate-700 hover:border-indigo-400"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFileSelected(e.target.files?.[0])}
            />
            <UploadCloud className="w-9 h-9 mx-auto text-indigo-500 mb-2" />
            <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
              Drag and drop an image here, or click to browse
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Supports single portraits, group photos, JPG, PNG, WEBP
            </p>
          </div>

          {previewUrl && (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
                <span className="truncate max-w-[200px]">{selectedFile?.name}</span>
                {result?.annotated_image_base64 && (
                  <button
                    type="button"
                    onClick={() => setShowAnnotated((prev) => !prev)}
                    className="inline-flex items-center gap-1 text-indigo-600 dark:text-indigo-400 font-medium"
                  >
                    <Eye className="w-3.5 h-3.5" />
                    {showAnnotated ? "Show Original" : "Show Detections"}
                  </button>
                )}
              </div>
              <div className="rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-slate-950 flex items-center justify-center max-h-80">
                <img
                  src={
                    showAnnotated && result?.annotated_image_base64
                      ? `data:image/png;base64,${result.annotated_image_base64}`
                      : previewUrl
                  }
                  alt="Uploaded facial preview"
                  className="max-h-80 w-auto object-contain"
                />
              </div>
            </div>
          )}

          <label className="flex items-start gap-2.5 text-xs text-slate-600 dark:text-slate-400 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={assumeCroppedFace}
              onChange={(e) => setAssumeCroppedFace(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>
              <strong>Pre-cropped 48&times;48 face mode:</strong> Bypass OpenCV face detector when
              testing tightly cropped FER-2013 dataset samples.
            </span>
          </label>

          <button
            type="button"
            disabled={!selectedFile || loading}
            onClick={handleAnalyze}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-xl bg-indigo-600 text-white font-semibold text-sm hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors shadow-sm"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Analyzing Facial Expression...
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                Analyze Expression
              </>
            )}
          </button>

          {error && (
            <div className="p-3 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800 text-xs text-red-700 dark:text-red-300">
              {error}
            </div>
          )}
        </div>

        {/* Prediction Results & Grad-CAM Column */}
        <div className="lg:col-span-7 space-y-7">
          {!result ? (
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-10 text-center space-y-3 shadow-sm">
              <ImageIcon className="w-10 h-10 mx-auto text-slate-400" />
              <h3 className="text-base font-semibold text-slate-800 dark:text-slate-200">
                Ready to Predict Facial Expressions
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 max-w-md mx-auto">
                Upload an image on the left and click <strong>Analyze Expression</strong> to detect
                faces, compute probabilities for all 7 expression classes, and inspect Grad-CAM
                attention heatmaps.
              </p>
            </div>
          ) : result.face_count === 0 ? (
            <div className="rounded-2xl border border-amber-200 dark:border-amber-900 bg-white dark:bg-slate-900 p-8 space-y-3 shadow-sm">
              <h3 className="text-base font-semibold text-amber-700 dark:text-amber-300">
                No Face Detected
              </h3>
              <p className="text-sm text-slate-600 dark:text-slate-300">{result.message}</p>
              <DisclaimerBanner text={result.disclaimer} />
            </div>
          ) : (
            <>
              {/* Multi-face selector */}
              {faces.length > 1 && (
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                    Detected Faces ({faces.length}):
                  </span>
                  {faces.map((face, idx) => (
                    <button
                      key={face.face_index}
                      type="button"
                      onClick={() => setSelectedFaceIdx(idx)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                        selectedFaceIdx === idx
                          ? "bg-indigo-600 text-white border-indigo-600"
                          : "bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 border-slate-200 dark:border-slate-700"
                      }`}
                    >
                      Face #{idx + 1}: {formatEmotionLabel(face.predicted_emotion)} (
                      {(face.confidence * 100).toFixed(1)}%)
                    </button>
                  ))}
                </div>
              )}

              {/* Active Face Results */}
              {activeFace && (
                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-6">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="flex items-center gap-4">
                      {activeFace.face_crop_base64 && (
                        <img
                          src={`data:image/png;base64,${activeFace.face_crop_base64}`}
                          alt="Detected 48x48 grayscale crop"
                          className="w-20 h-20 rounded-xl border border-slate-200 dark:border-slate-700 object-cover bg-slate-950"
                        />
                      )}
                      <div>
                        <p className="text-xs text-slate-500 dark:text-slate-400">
                          Predicted Facial Expression (Model Output)
                        </p>
                        <div className="flex items-center gap-2.5 mt-1">
                          <span
                            className={`px-3 py-1 rounded-full text-sm font-bold border ${
                              emotionStyle?.badgeClass || ""
                            }`}
                          >
                            {formatEmotionLabel(activeFace.predicted_emotion)}
                          </span>
                          <span className="text-2xl font-bold text-slate-900 dark:text-white tabular-nums">
                            {(activeFace.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                          Box: x={activeFace.bounding_box.x}, y={activeFace.bounding_box.y},{" "}
                          {activeFace.bounding_box.width}&times;{activeFace.bounding_box.height}px
                        </p>
                      </div>
                    </div>
                  </div>

                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
                      Class Probability Distribution (All 7 Categories)
                    </h4>
                    <ProbabilityChart probabilities={activeFace.probabilities} height={235} />
                  </div>

                  <DisclaimerBanner text={result.disclaimer} />
                </div>
              )}

              {/* Grad-CAM Explainable AI Card */}
              {activeGradcam && (
                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-slate-900 dark:text-white">
                        Grad-CAM Attention Visualization
                      </h3>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        Target Layer: <span className="font-mono">{activeGradcam.target_layer}</span>{" "}
                        &bull; Explaining class:{" "}
                        <strong>{formatEmotionLabel(activeGradcam.target_emotion)}</strong> (
                        {(activeGradcam.target_probability * 100).toFixed(1)}%)
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <label htmlFor="gradcam-class" className="text-xs text-slate-500">
                        Inspect Class:
                      </label>
                      <select
                        id="gradcam-class"
                        value={gradcamTargetEmotion}
                        disabled={gradcamLoading}
                        onChange={(e) => handleRecomputeGradcam(e.target.value)}
                        className="text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-1.5"
                      >
                        <option value="">Top Predicted</option>
                        {emotionsList.map((emo) => (
                          <option key={emo} value={emo}>
                            {formatEmotionLabel(emo)}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  {gradcamLoading ? (
                    <div className="py-8 flex items-center justify-center gap-2 text-xs text-slate-500">
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Recomputing Grad-CAM heatmap...
                    </div>
                  ) : (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 text-center space-y-2 bg-slate-50 dark:bg-slate-950/60">
                        <p className="text-xs font-medium text-slate-600 dark:text-slate-300">
                          Original 48&times;48 Face Input
                        </p>
                        <img
                          src={`data:image/png;base64,${activeGradcam.original_face_base64}`}
                          alt="Original preprocessed face"
                          className="w-44 h-44 mx-auto rounded-lg object-contain"
                        />
                      </div>
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 text-center space-y-2 bg-slate-50 dark:bg-slate-950/60">
                        <p className="text-xs font-medium text-slate-600 dark:text-slate-300">
                          Grad-CAM Heatmap Overlay
                        </p>
                        <img
                          src={`data:image/png;base64,${activeGradcam.heatmap_overlay_base64}`}
                          alt="Grad-CAM spatial attention heatmap"
                          className="w-44 h-44 mx-auto rounded-lg object-contain"
                        />
                      </div>
                    </div>
                  )}

                  <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed bg-slate-50 dark:bg-slate-800/60 p-3 rounded-xl">
                    {activeGradcam.explanation}
                  </p>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
