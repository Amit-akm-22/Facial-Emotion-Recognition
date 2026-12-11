import { AlertCircle } from "lucide-react";

export default function DisclaimerBanner({ text }) {
  return (
    <div className="flex items-start gap-2.5 p-3.5 rounded-xl border border-amber-200 dark:border-amber-900/70 bg-amber-50/80 dark:bg-amber-950/30 text-amber-900 dark:text-amber-200 text-xs leading-relaxed">
      <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
      <p>
        {text ||
          "Model outputs reflect statistical likelihoods over visible facial expression patterns from FER-2013—not psychological measurements or proof of internal emotional state."}
      </p>
    </div>
  );
}
