import { ArrowRight, BarChart3, Camera, CheckCircle2, Cpu, Layers, Upload } from "lucide-react";
import { EMOTION_STYLES } from "../constants/emotions";

function StatCard({ label, value, subtext }) {
  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm">
      <p className="text-xs font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
        {label}
      </p>
      <p className="mt-2.5 text-2xl font-bold text-slate-900 dark:text-white tabular-nums">{value}</p>
      {subtext && <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400">{subtext}</p>}
    </div>
  );
}

export default function DashboardPage({ health, modelInfo, emotionsData, analytics, onNavigate }) {
  const testMetrics = analytics?.classification_report?.test_metrics;
  const valMetrics = analytics?.training_history?.best_checkpoint_validation_metrics;
  const datasetSizes = analytics?.dataset_summary?.split_sizes;

  const emotionsList = emotionsData?.emotions || [];

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Hero */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-gradient-to-br from-indigo-600 via-indigo-700 to-slate-900 text-white p-7 sm:p-10 shadow-md">
        <div className="max-w-3xl space-y-4">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-white/15 backdrop-blur">
            <Cpu className="w-3.5 h-3.5" />
            Deep Learning &bull; Computer Vision System
          </span>
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">
            AI-Based Facial Emotion Recognition
          </h2>
          <p className="text-sm sm:text-base text-indigo-100 leading-relaxed">
            Trained on the FER-2013 grayscale facial dataset using a custom Convolutional Neural Network
            (TensorFlow/Keras), OpenCV Haar Cascade face detection, FastAPI inference endpoints, and
            Grad-CAM attention visualization.
          </p>
          <div className="pt-3 flex flex-wrap gap-3.5">
            <button
              type="button"
              onClick={() => onNavigate("predict")}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white text-indigo-700 font-semibold text-sm hover:bg-indigo-50 transition-colors shadow-sm"
            >
              <Upload className="w-4 h-4" />
              Analyze an Image
            </button>
            <button
              type="button"
              onClick={() => onNavigate("webcam")}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-500/40 border border-white/25 text-white font-semibold text-sm hover:bg-indigo-500/60 transition-colors"
            >
              <Camera className="w-4 h-4" />
              Live Webcam
            </button>
            <button
              type="button"
              onClick={() => onNavigate("analytics")}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900/40 border border-white/20 text-white font-semibold text-sm hover:bg-slate-900/60 transition-colors"
            >
              <BarChart3 className="w-4 h-4" />
              Model Analytics
            </button>
          </div>
        </div>
      </section>

      {/* Metrics & Model Summary */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <StatCard
          label="Expression Categories"
          value={emotionsData?.count ?? 7}
          subtext="FER-2013 seven-class taxonomy"
        />
        <StatCard
          label="Input Dimensions"
          value={
            modelInfo?.input_shape
              ? `${modelInfo.input_shape[0]} x ${modelInfo.input_shape[1]} x ${modelInfo.input_shape[2]}`
              : "48 x 48 x 1"
          }
          subtext="Normalized grayscale face crops"
        />
        <StatCard
          label="Validation Accuracy"
          value={
            valMetrics?.val_accuracy != null
              ? `${(valMetrics.val_accuracy * 100).toFixed(2)}%`
              : "Not available"
          }
          subtext={
            analytics?.training_history?.epochs_completed
              ? `Best checkpoint (${analytics.training_history.epochs_completed} epochs run)`
              : "Train model to populate"
          }
        />
        <StatCard
          label="Test Set Accuracy"
          value={
            testMetrics?.accuracy != null
              ? `${(testMetrics.accuracy * 100).toFixed(2)}%`
              : "Not evaluated"
          }
          subtext={
            analytics?.classification_report?.test_samples
              ? `Held-out Data/test (${analytics.classification_report.test_samples.toLocaleString()} images)`
              : "Run evaluate.py to populate"
          }
        />
      </section>

      {/* Categories & Model Technical Card */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-5">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-900 dark:text-white">
              Supported Expression Categories
            </h3>
            <span className="text-xs text-slate-500 dark:text-slate-400">7 classes</span>
          </div>
          <div className="flex flex-wrap gap-2.5">
            {(emotionsList.length > 0
              ? emotionsList
              : Object.keys(EMOTION_STYLES).map((name, idx) => ({
                  index: idx,
                  name,
                  display_name: EMOTION_STYLES[name].label,
                }))
            ).map((item) => {
              const style = EMOTION_STYLES[item.name];
              return (
                <span
                  key={item.name}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-medium border ${
                    style?.badgeClass || "bg-slate-100 text-slate-700"
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: style?.color || "#6366f1" }}
                  />
                  {item.display_name}
                </span>
              );
            })}
          </div>
          {datasetSizes && (
            <div className="pt-3 border-t border-slate-100 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-400 flex flex-wrap gap-x-6 gap-y-1.5">
              <span>Train split: {datasetSizes.train.toLocaleString()}</span>
              <span>Validation split: {datasetSizes.validation.toLocaleString()}</span>
              <span>Held-out test: {datasetSizes.test.toLocaleString()}</span>
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-900 dark:text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-indigo-500" />
              Loaded Model Details
            </h3>
            {health?.model_loaded && (
              <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-600 dark:text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5" /> Loaded
              </span>
            )}
          </div>
          <dl className="grid grid-cols-2 gap-4 text-sm">
            <div>
              <dt className="text-xs text-slate-500 dark:text-slate-400">Model Name</dt>
              <dd className="font-medium text-slate-900 dark:text-slate-100">
                {modelInfo?.model_name || "Unavailable"}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500 dark:text-slate-400">Parameters</dt>
              <dd className="font-medium text-slate-900 dark:text-slate-100 tabular-nums">
                {modelInfo?.total_params ? modelInfo.total_params.toLocaleString() : "—"}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500 dark:text-slate-400">Grad-CAM Target Layer</dt>
              <dd className="font-mono text-xs text-slate-800 dark:text-slate-200 mt-0.5">
                {modelInfo?.last_conv_layer || "—"}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500 dark:text-slate-400">Test Macro F1</dt>
              <dd className="font-medium text-slate-900 dark:text-slate-100 tabular-nums">
                {testMetrics?.f1_macro != null
                  ? `${(testMetrics.f1_macro * 100).toFixed(2)}%`
                  : "—"}
              </dd>
            </div>
          </dl>
        </div>
      </section>

      {/* Quick Feature Cards */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {[
          {
            tab: "predict",
            title: "Image Upload & Grad-CAM",
            desc: "Upload portrait or group images, detect multiple faces, inspect 7-class scores, and view Grad-CAM spatial attention maps.",
          },
          {
            tab: "webcam",
            title: "Real-Time Webcam Inference",
            desc: "Stream live frames from your camera at a controlled interval with instant face bounding boxes and probability charts.",
          },
          {
            tab: "analytics",
            title: "Training & Test Evaluation",
            desc: "Inspect real accuracy/loss learning curves, confusion matrix, and per-class precision, recall, and F1 scores.",
          },
        ].map((card) => (
          <button
            key={card.tab}
            type="button"
            onClick={() => onNavigate(card.tab)}
            className="text-left rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 hover:border-indigo-400 dark:hover:border-indigo-500 transition-all shadow-sm group"
          >
            <h4 className="font-semibold text-slate-900 dark:text-white flex items-center justify-between">
              <span>{card.title}</span>
              <ArrowRight className="w-4 h-4 text-slate-400 group-hover:text-indigo-500 group-hover:translate-x-0.5 transition-transform" />
            </h4>
            <p className="mt-2 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
              {card.desc}
            </p>
          </button>
        ))}
      </section>
    </div>
  );
}
