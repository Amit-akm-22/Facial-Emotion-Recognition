export const EMOTION_STYLES = {
  angry: {
    label: "Angry",
    color: "#ef4444",
    badgeClass: "bg-red-100 text-red-800 dark:bg-red-950/60 dark:text-red-300 border-red-200 dark:border-red-800",
  },
  disgust: {
    label: "Disgust",
    color: "#84cc16",
    badgeClass: "bg-lime-100 text-lime-800 dark:bg-lime-950/60 dark:text-lime-300 border-lime-200 dark:border-lime-800",
  },
  fear: {
    label: "Fear",
    color: "#a855f7",
    badgeClass: "bg-purple-100 text-purple-800 dark:bg-purple-950/60 dark:text-purple-300 border-purple-200 dark:border-purple-800",
  },
  happy: {
    label: "Happy",
    color: "#10b981",
    badgeClass: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800",
  },
  neutral: {
    label: "Neutral",
    color: "#64748b",
    badgeClass: "bg-slate-100 text-slate-800 dark:bg-slate-800/80 dark:text-slate-200 border-slate-200 dark:border-slate-700",
  },
  sad: {
    label: "Sad",
    color: "#3b82f6",
    badgeClass: "bg-blue-100 text-blue-800 dark:bg-blue-950/60 dark:text-blue-300 border-blue-200 dark:border-blue-800",
  },
  surprise: {
    label: "Surprise",
    color: "#f59e0b",
    badgeClass: "bg-amber-100 text-amber-800 dark:bg-amber-950/60 dark:text-amber-300 border-amber-200 dark:border-amber-800",
  },
};

export function formatEmotionLabel(emotion) {
  if (!emotion) return "Unknown";
  return EMOTION_STYLES[emotion]?.label || emotion.charAt(0).toUpperCase() + emotion.slice(1);
}

export function getEmotionColor(emotion) {
  return EMOTION_STYLES[emotion]?.color || "#6366f1";
}
