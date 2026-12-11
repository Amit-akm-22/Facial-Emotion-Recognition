export default function AboutPage() {
  return (
    <div className="space-y-8 animate-fade-in max-w-4xl mx-auto">
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-7 sm:p-9 shadow-sm space-y-4">
        <h2 className="text-xl font-bold text-slate-900 dark:text-white">
          About the Facial Emotion Recognition System
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
          Facial Expression Recognition (FER) applies computer vision and deep learning to classify
          visible facial muscle configurations into standardized expression categories. This system
          was trained end-to-end on the FER-2013 dataset using a custom Convolutional Neural Network
          (CNN), paired with OpenCV Haar Cascade face localization, a FastAPI inference server, and a
          React + Tailwind + Recharts interface.
        </p>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm space-y-3">
          <h3 className="text-base font-semibold text-slate-900 dark:text-white">
            How the CNN Architecture Works
          </h3>
          <ul className="text-xs text-slate-600 dark:text-slate-300 space-y-2 list-disc list-inside leading-relaxed">
            <li>
              <strong>Input Layer:</strong> Receives 48&times;48 single-channel grayscale crops
              normalized from [0, 255] to [0.0, 1.0].
            </li>
            <li>
              <strong>Convolutional Feature Blocks:</strong> Four progressive blocks (32, 64, 128,
              and 256 filters) using 3&times;3 convolutions, Batch Normalization, ReLU activations,
              Max Pooling, and Dropout regularization.
            </li>
            <li>
              <strong>Global Average Pooling &amp; Head:</strong> Summarizes the final 6&times;6
              spatial feature maps (preserving compatibility with Grad-CAM), followed by a 128-unit
              Dense layer and a 7-class Softmax output.
            </li>
          </ul>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm space-y-3">
          <h3 className="text-base font-semibold text-slate-900 dark:text-white">
            Dataset &amp; Technology Stack
          </h3>
          <ul className="text-xs text-slate-600 dark:text-slate-300 space-y-2 list-disc list-inside leading-relaxed">
            <li>
              <strong>Dataset:</strong> FER-2013 (28,709 train images split 85%/15% into train &amp;
              validation; 7,178 separate test images).
            </li>
            <li>
              <strong>Deep Learning &amp; CV:</strong> Python, TensorFlow/Keras, OpenCV, NumPy,
              Matplotlib, Scikit-learn.
            </li>
            <li>
              <strong>Full Stack:</strong> FastAPI, Uvicorn, Pydantic, React.js, Vite, Tailwind CSS,
              and Recharts.
            </li>
          </ul>
        </div>
      </section>

      <section className="rounded-2xl border border-amber-200 dark:border-amber-900/70 bg-amber-50/60 dark:bg-amber-950/20 p-6 space-y-2">
        <h3 className="text-base font-semibold text-amber-900 dark:text-amber-200">
          Important Limitations &amp; Responsible Use
        </h3>
        <ul className="text-xs text-amber-900/90 dark:text-amber-200/90 space-y-1.5 list-disc list-inside leading-relaxed">
          <li>
            Predictions classify <em>visible facial expression patterns</em>, not a person&apos;s
            actual internal emotional or mental state.
          </li>
          <li>
            FER-2013 exhibits class imbalance (e.g., 436 <code>disgust</code> vs 7,215{" "}
            <code>happy</code> training images) and contains low-resolution 48&times;48 grayscale
            crops, which limits ceiling accuracy even for human annotators.
          </li>
          <li>
            OpenCV Haar Cascade works best on well-lit, front-facing faces and may miss extreme head
            angles or occluded faces.
          </li>
        </ul>
      </section>
    </div>
  );
}
