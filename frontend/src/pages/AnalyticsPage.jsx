import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { buildArtifactUrl } from "../api/client";
import { formatEmotionLabel } from "../constants/emotions";

export default function AnalyticsPage({ analytics }) {
  if (!analytics) {
    return (
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center text-sm text-slate-500">
        Loading model analytics from backend...
      </div>
    );
  }

  const history = analytics.training_history;
  const report = analytics.classification_report;
  const artifacts = analytics.artifact_urls || {};

  const epochSeries = history?.history?.accuracy
    ? history.history.accuracy.map((acc, idx) => ({
        epoch: idx + 1,
        train_accuracy: Number((acc * 100).toFixed(2)),
        val_accuracy: Number((history.history.val_accuracy[idx] * 100).toFixed(2)),
        train_loss: Number(history.history.loss[idx].toFixed(4)),
        val_loss: Number(history.history.val_loss[idx].toFixed(4)),
      }))
    : [];

  const perClassSeries = report?.per_class_metrics
    ? Object.entries(report.per_class_metrics).map(([emotion, vals]) => ({
        emotion: formatEmotionLabel(emotion),
        precision: Number((vals.precision * 100).toFixed(2)),
        recall: Number((vals.recall * 100).toFixed(2)),
        f1_score: Number((vals.f1_score * 100).toFixed(2)),
        support: vals.support,
      }))
    : [];

  const cm = report?.confusion_matrix || [];
  const emotions = report?.emotions || [];
  const testMetrics = report?.test_metrics;
  const valRef = history?.best_checkpoint_validation_metrics;

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Validation vs Test Explicit Separation */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-3">
          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
            Validation Split (Model Selection)
          </span>
          {valRef ? (
            <div className="grid grid-cols-2 gap-4 pt-2">
              <div>
                <p className="text-xs text-slate-500">Best Val Accuracy</p>
                <p className="text-2xl font-bold tabular-nums">
                  {(valRef.val_accuracy * 100).toFixed(2)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Best Val Loss</p>
                <p className="text-2xl font-bold tabular-nums">{valRef.val_loss.toFixed(4)}</p>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">No training history file found yet.</p>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 shadow-sm space-y-3">
          <span className="text-xs font-semibold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
            Held-Out Test Split (Data/test &mdash; Unseen During Training)
          </span>
          {testMetrics ? (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
              <div>
                <p className="text-xs text-slate-500">Accuracy</p>
                <p className="text-xl font-bold tabular-nums">
                  {(testMetrics.accuracy * 100).toFixed(2)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Macro F1</p>
                <p className="text-xl font-bold tabular-nums">
                  {(testMetrics.f1_macro * 100).toFixed(2)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Weighted F1</p>
                <p className="text-xl font-bold tabular-nums">
                  {(testMetrics.f1_weighted * 100).toFixed(2)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Test Loss</p>
                <p className="text-xl font-bold tabular-nums">{testMetrics.loss.toFixed(4)}</p>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">Run ml/evaluate.py to compute test metrics.</p>
          )}
        </div>
      </section>

      {/* Training Curves */}
      {epochSeries.length > 0 && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm">
            <h3 className="text-base font-semibold mb-4">Training vs Validation Accuracy (%)</h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={epochSeries}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.25} />
                  <XAxis dataKey="epoch" tick={{ fontSize: 12, fill: "#64748b" }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: "#64748b" }} />
                  <Tooltip />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="train_accuracy"
                    name="Train Accuracy %"
                    stroke="#2563eb"
                    strokeWidth={2}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="val_accuracy"
                    name="Validation Accuracy %"
                    stroke="#10b981"
                    strokeWidth={2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm">
            <h3 className="text-base font-semibold mb-4">Training vs Validation Loss</h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={epochSeries}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.25} />
                  <XAxis dataKey="epoch" tick={{ fontSize: 12, fill: "#64748b" }} />
                  <YAxis tick={{ fontSize: 12, fill: "#64748b" }} />
                  <Tooltip />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="train_loss"
                    name="Train Loss"
                    stroke="#ef4444"
                    strokeWidth={2}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="val_loss"
                    name="Validation Loss"
                    stroke="#f59e0b"
                    strokeWidth={2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>
      )}

      {/* Per-class Precision / Recall / F1 */}
      {perClassSeries.length > 0 && (
        <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm space-y-5">
          <h3 className="text-base font-semibold">Per-Class Test Precision, Recall &amp; F1-Score (%)</h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perClassSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.25} />
                <XAxis dataKey="emotion" tick={{ fontSize: 12, fill: "#64748b" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: "#64748b" }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="precision" name="Precision %" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="recall" name="Recall %" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1_score" name="F1-Score %" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-4">Emotion</th>
                  <th className="py-2 px-4">Precision</th>
                  <th className="py-2 px-4">Recall</th>
                  <th className="py-2 px-4">F1-Score</th>
                  <th className="py-2 pl-4">Test Support</th>
                </tr>
              </thead>
              <tbody>
                {perClassSeries.map((row) => (
                  <tr key={row.emotion} className="border-b border-slate-100 dark:border-slate-800/60">
                    <td className="py-2 pr-4 font-semibold">{row.emotion}</td>
                    <td className="py-2 px-4 tabular-nums">{row.precision}%</td>
                    <td className="py-2 px-4 tabular-nums">{row.recall}%</td>
                    <td className="py-2 px-4 tabular-nums">{row.f1_score}%</td>
                    <td className="py-2 pl-4 tabular-nums">{row.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Confusion Matrix & Difficult Classes */}
      {cm.length > 0 && (
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-8 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm overflow-x-auto">
            <h3 className="text-base font-semibold mb-4">Test Confusion Matrix (Counts)</h3>
            <table className="w-full text-xs text-center border-collapse">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-500">True \ Pred</th>
                  {emotions.map((emo) => (
                    <th key={emo} className="p-2 font-medium text-slate-600 dark:text-slate-300">
                      {formatEmotionLabel(emo)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.map((row, rIdx) => {
                  const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                  return (
                    <tr key={emotions[rIdx]} className="border-t border-slate-100 dark:border-slate-800">
                      <td className="p-2 text-left font-semibold">{formatEmotionLabel(emotions[rIdx])}</td>
                      {row.map((val, cIdx) => {
                        const pct = val / rowSum;
                        const isDiag = rIdx === cIdx;
                        return (
                          <td
                            key={`${rIdx}-${cIdx}`}
                            className="p-2 tabular-nums rounded"
                            style={{
                              backgroundColor: isDiag
                                ? `rgba(16, 185, 129, ${Math.max(0.12, pct * 0.75)})`
                                : val > 0
                                ? `rgba(239, 68, 68, ${Math.min(0.45, pct * 0.8)})`
                                : "transparent",
                            }}
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="lg:col-span-4 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm space-y-3">
            <h3 className="text-base font-semibold">Most Difficult Categories</h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Lowest F1-score classes on the unseen test split and their primary confusions:
            </p>
            <div className="space-y-3">
              {(report?.difficult_classes_analysis || []).map((item) => (
                <div
                  key={item.emotion}
                  className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/50 text-xs space-y-1"
                >
                  <div className="flex justify-between font-semibold">
                    <span>{formatEmotionLabel(item.emotion)}</span>
                    <span className="tabular-nums">F1: {(item.f1_score * 100).toFixed(1)}%</span>
                  </div>
                  <p className="text-slate-600 dark:text-slate-400">
                    Most often confused with{" "}
                    <strong>{formatEmotionLabel(item.most_often_confused_with)}</strong> (
                    {item.confused_count} samples).
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Saved Matplotlib Graphs */}
      {Object.keys(artifacts).length > 0 && (
        <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm space-y-4">
          <h3 className="text-base font-semibold">Generated Dataset &amp; Evaluation Figures</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              { key: "dataset_distribution", caption: "FER-2013 Train vs Test Class Distribution" },
              { key: "sample_images", caption: "Sample Grayscale Facial Images Across All 7 Categories" },
              { key: "confusion_matrix", caption: "Held-Out Test Confusion Matrix (Counts & Recall %)" },
              { key: "per_class_metrics", caption: "Per-Class Precision, Recall & F1-Score" },
            ].map(({ key, caption }) =>
              artifacts[key] ? (
                <figure
                  key={key}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 bg-slate-50 dark:bg-slate-950 space-y-2"
                >
                  <img
                    src={buildArtifactUrl(artifacts[key])}
                    alt={caption}
                    className="w-full h-auto rounded-lg"
                  />
                  <figcaption className="text-xs text-slate-500 dark:text-slate-400 text-center">
                    {caption}
                  </figcaption>
                </figure>
              ) : null
            )}
          </div>
        </section>
      )}
    </div>
  );
}
