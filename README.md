<div align="center">

<img src="assets/hero-banner.svg" alt="AI-Based Facial Emotion Recognition Banner" width="100%" />

<br />
<br />

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.19](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.14-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.167-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-3.4-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Pytest](https://img.shields.io/badge/Tests-7%2F7_Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](tests/)

<br />

**A full-stack Deep Learning & Computer Vision web application that detects single or multiple faces, classifies seven facial expression categories using a custom CNN trained on FER-2013, and visualizes CNN spatial attention with Grad-CAM.**

<br />

[Live Demo](#-live-model-demo) &bull;
[Features](#-key-features) &bull;
[CNN Architecture](#-cnn-architecture) &bull;
[Results](#-observed-model-results) &bull;
[Quick Start](#-installation--setup-windows-powershell) &bull;
[API Docs](#-api-documentation)

</div>

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## Live Model Demo

Real-time webcam expression recognition running live in the React + Tailwind + Recharts web dashboard (`Happy — 87.1%` model probability with bounding-box overlay, live 7-class probability distribution chart, and transient in-memory privacy notice):

<div align="center">
  <img src="image.png" alt="Live Webcam Facial Emotion Recognition Demo" width="96%" />
</div>

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## Key Features

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>&#x1F9E0; Custom CNN + Optional Transfer Learning</h3>
      <ul>
        <li>4-block custom CNN (<code>617,895</code> params) built with TensorFlow/Keras, BatchNorm, ReLU, MaxPooling, Dropout, and GlobalAveragePooling2D.</li>
        <li>Optional <code>--arch mobilenetv2</code> experiment saved separately so the baseline checkpoint stays intact.</li>
        <li>Training-only augmentations, Adam, EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>&#x1F441;&#xFE0F; OpenCV Face Detection &amp; Multi-Face Support</h3>
      <ul>
        <li>Detects <strong>0, 1, or multiple faces</strong> per image via OpenCV Haar Cascade (<code>haarcascade_frontalface_default.xml</code>).</li>
        <li>Handles no-face uploads cleanly without fabricating predictions.</li>
        <li>Includes an optional <strong>Pre-cropped 48&times;48 Mode</strong> for testing aligned FER-2013 samples directly.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>&#x1F525; Explainable AI (Grad-CAM)</h3>
      <ul>
        <li>Computes class-specific spatial attention heatmaps via <code>tf.GradientTape</code> on <code>last_conv_relu</code>.</li>
        <li>Displays original <code>48&times;48</code> crop side-by-side with JET colormap attention overlays.</li>
        <li>Includes per-class inspection dropdown to compare regions driving each prediction.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>&#x26A1; Full-Stack FastAPI + React Dashboard</h3>
      <ul>
        <li>FastAPI lifespan loader keeps the Keras model and Haar detector warm in memory.</li>
        <li>Responsive React + Vite + Tailwind + Recharts UI with Dark/Light mode toggle.</li>
        <li>Throttled webcam inference with an in-flight request lock; zero frames stored on disk.</li>
      </ul>
    </td>
  </tr>
</table>

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## CNN Architecture

<div align="center">
  <img src="assets/cnn-pipeline-3d.svg" alt="Animated 3D CNN Architecture Pipeline" width="100%" />
</div>

<br />

Defined in [ml/model.py](ml/model.py) (`build_custom_cnn`):

1. **Input Layer**: `(48, 48, 1)` normalized grayscale face crop (`[0.0, 1.0]`).
2. **Block 1 (`48×48 → 24×24`)**: 2&times; `Conv2D(32, 3×3)` + `BatchNormalization` + `ReLU` &rarr; `MaxPooling2D(2×2)` &rarr; `Dropout(0.20)`.
3. **Block 2 (`24×24 → 12×12`)**: 2&times; `Conv2D(64, 3×3)` + `BatchNormalization` + `ReLU` &rarr; `MaxPooling2D(2×2)` &rarr; `Dropout(0.25)`.
4. **Block 3 (`12×12 → 6×6`)**: 2&times; `Conv2D(128, 3×3)` + `BatchNormalization` + `ReLU` &rarr; `MaxPooling2D(2×2)` &rarr; `Dropout(0.25)`.
5. **Block 4 (`6×6` Spatial Map)**: `Conv2D(256, 3×3, name="last_conv")` + `BatchNormalization` + `ReLU` (`last_conv_relu`) preserved at `6×6` spatial resolution for crisp Grad-CAM overlays.
6. **Classification Head**: `GlobalAveragePooling2D` &rarr; `Dropout(0.35)` &rarr; `Dense(128)` + `BatchNormalization` + `ReLU` &rarr; `Dropout(0.30)` &rarr; `Dense(7, activation="softmax")`.

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## Dataset Description (FER-2013)

Uses the existing `Data/train` and `Data/test` folders directly (`35,887` verified `48 × 48` single-channel `.jpg` images, `0` corrupted files). `Data/` is **never committed or modified**.

<details>
<summary><strong>View Full Train / Validation / Test Class Counts &amp; Imbalance Handling</strong></summary>

<br />

| Emotion | `Data/train` (Total: 28,709) | Train (85%) | Validation (15%) | `Data/test` (Total: 7,178) |
|---|---:|---:|---:|---:|
| `angry` | 3,995 | 3,396 | 599 | 958 |
| `disgust` | 436 | 371 | 65 | 111 |
| `fear` | 4,097 | 3,482 | 615 | 1,024 |
| `happy` | 7,215 | 6,133 | 1,082 | 1,774 |
| `neutral` | 4,965 | 4,220 | 745 | 1,233 |
| `sad` | 4,830 | 4,105 | 725 | 1,247 |
| `surprise` | 3,171 | 2,695 | 476 | 831 |

To handle the ~16.5:1 imbalance between `happy` and `disgust`, training uses stratified train/validation splitting (`Data/test` stays strictly isolated) and softened balanced class weights ($w_c^{0.5}$, mean-normalized).

</details>

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## Observed Model Results

All metrics below were measured directly by running [ml/train.py](ml/train.py) (25 epochs on CPU) and [ml/evaluate.py](ml/evaluate.py) on the unseen `7,178`-image `Data/test` split:

| Split | Samples | Accuracy | Loss | Notes |
|---|---:|---:|---:|---|
| **Validation** (`Data/train` 15% split) | 4,307 | **58.28%** | 1.1193 | Best checkpoint at Epoch 22 |
| **Held-Out Test** (`Data/test`) | 7,178 | **57.94%** | 1.1120 | Macro F1: **0.5230** &bull; Weighted F1: **0.5692** |

<details>
<summary><strong>View Per-Class Test Precision, Recall, F1-Score &amp; Hardest Categories</strong></summary>

<br />

| Category | Precision | Recall | F1-Score | Test Support |
|---|---:|---:|---:|---:|
| `happy` | 0.8485 | 0.8145 | 0.8312 | 1,774 |
| `surprise` | 0.5600 | 0.8255 | 0.6673 | 831 |
| `neutral` | 0.5784 | 0.4874 | 0.5290 | 1,233 |
| `angry` | 0.5022 | 0.4770 | 0.4893 | 958 |
| `sad` | 0.4126 | 0.5758 | 0.4807 | 1,247 |
| `disgust` | 0.4667 | 0.3153 | 0.3763 | 111 |
| `fear` | 0.4465 | 0.2119 | 0.2874 | 1,024 |

- **Hardest Categories**: `fear` (F1 `0.2874`, confused with `sad` on 333 samples), `disgust` (F1 `0.3763`, low training representation and confused with `angry` on 36 samples), and `sad` (F1 `0.4807`, confused with `neutral` on 173 samples).

</details>

### Visual Evaluation Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/graphs/dataset_distribution.png" alt="Dataset Class Distribution" width="100%" />
      <br /><sub><strong>FER-2013 Class Distribution</strong></sub>
    </td>
    <td width="50%" align="center">
      <img src="results/graphs/sample_images.png" alt="Sample Grayscale Facial Images" width="100%" />
      <br /><sub><strong>Sample 48&times;48 Grayscale Images</strong></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/graphs/performance_over_epochs.png" alt="Accuracy and Loss Over Epochs" width="100%" />
      <br /><sub><strong>Training vs Validation Curves</strong></sub>
    </td>
    <td width="50%" align="center">
      <img src="results/confusion_matrix.png" alt="Test Confusion Matrix" width="100%" />
      <br /><sub><strong>Held-Out Test Confusion Matrix</strong></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="results/graphs/per_class_metrics.png" alt="Per-Class Test Precision Recall F1" width="85%" />
  <br /><sub><strong>Per-Class Test Precision, Recall &amp; F1-Score</strong></sub>
</p>

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## Project Structure

<details>
<summary><strong>View Complete Repository Layout</strong></summary>

```text
Facial-Emotion-Recognition/
├── assets/                       # Custom animated SVG hero banner, 3D pipeline & dividers
├── Data/                         # Local FER-2013 train/ and test/ folders (excluded from Git)
├── notebooks/
│   └── dataset_exploration.ipynb # Exploratory dataset & preprocessing notebook
├── ml/
│   ├── config.py                 # Relative paths, canonical emotion labels, constants
│   ├── data_loader.py            # Safe grayscale image loading & EDA plotting
│   ├── preprocessing.py          # Normalization, stratified split, class weights, .npz cache
│   ├── model.py                  # Custom CNN + optional MobileNetV2 comparison experiment
│   ├── train.py                  # Training loop, callbacks, curves & JSON history
│   ├── evaluate.py               # Held-out test evaluation, confusion matrix & error analysis
│   ├── predict.py                # OpenCV Haar Cascade face detection & batch CNN inference
│   └── gradcam.py                # Grad-CAM spatial attention heatmaps
├── models/
│   └── emotion_model.keras       # Trained baseline CNN checkpoint (7.2 MB)
├── results/
│   ├── graphs/                   # Dataset, training, and per-class metric charts
│   ├── confusion_matrix.png
│   ├── dataset_summary.json
│   ├── training_history.json
│   └── classification_report.json
├── backend/
│   ├── main.py                   # FastAPI app, lifespan model loader, CORS, /api/artifacts
│   ├── config.py                 # Env-configurable settings (default port 8001)
│   ├── routes/                   # health.py, predict.py, analytics.py
│   ├── schemas/                  # prediction.py (Pydantic v2 schemas)
│   └── services/                 # emotion_service.py (singleton inference & Grad-CAM)
├── frontend/
│   ├── src/
│   │   ├── api/client.js         # Fetch wrappers (default API_BASE_URL: http://127.0.0.1:8001)
│   │   ├── components/           # Navbar, ProbabilityChart, DisclaimerBanner
│   │   ├── constants/            # Emotion colors & badge classes
│   │   └── pages/                # Dashboard, Predict, Webcam, Analytics, About
│   └── package.json
├── tests/
│   ├── test_ml_pipeline.py
│   └── test_api.py
├── image.png                     # Live webcam demo screenshot
├── check_data.py
├── requirements.txt
├── .env.example
└── README.md
```

</details>

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## Installation & Setup (Windows PowerShell)

```powershell
# 1. Create & activate Python 3.12 virtual environment from project root
C:\Users\ABC\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies (TensorFlow, OpenCV < 5.0, FastAPI, Scikit-learn, Pytest)
pip install -r requirements.txt

# 3. Install React frontend dependencies
npm --prefix frontend install
```

### Dataset, Training & Evaluation Commands

```powershell
# Verify FER-2013 Data/train and Data/test integrity
.\.venv\Scripts\python.exe check_data.py

# Preprocess data & generate EDA visualizations
.\.venv\Scripts\python.exe -m ml.preprocessing

# Train baseline CNN (saves models/emotion_model.keras)
.\.venv\Scripts\python.exe -m ml.train --epochs 25 --batch-size 128

# Optional MobileNetV2 transfer-learning comparison (separate output file)
.\.venv\Scripts\python.exe -m ml.train --arch mobilenetv2 --epochs 15 --batch-size 64

# Evaluate on held-out Data/test split
.\.venv\Scripts\python.exe -m ml.evaluate
```

### Run Backend & Frontend

```powershell
# Terminal 1: Start FastAPI backend on port 8001
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001

# Terminal 2: Start React + Vite frontend (http://127.0.0.1:5173)
npm --prefix frontend run dev
```

### Automated Tests & Production Build

```powershell
.\.venv\Scripts\python.exe -m pytest -v
npm --prefix frontend run build
```

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## API Documentation

Interactive Swagger docs are served at `http://127.0.0.1:8001/docs` while running the backend.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` / `HEAD` | `/api/health` | Verifies service availability, model load state, and Haar Cascade detector state. |
| `GET` / `HEAD` | `/api/ping` | Ultra-lightweight keep-alive probe for uptime monitors and Render wake-ups. |
| `GET` | `/api/emotions` | Returns all 7 canonical expression categories and output disclaimer. |
| `GET` | `/api/model-info` | Returns model name, `(48, 48, 1)` input shape, `617,895` parameters, and saved accuracy metrics. |
| `GET` | `/api/analytics` | Returns real JSON payloads from `results/` and static graph URLs under `/api/artifacts/...`. |
| `POST` | `/api/predict` | Detects 0, 1, or multiple faces and returns bounding boxes, top label, 7 probabilities, and optional Grad-CAM. |
| `POST` | `/api/gradcam` | Generates side-by-side original face crop and Grad-CAM spatial attention heatmap overlays. |

### Keeping Render Free Tier Awake & Auto-Wake

- **Frontend Auto-Wake & Session Heartbeat**: On load, the React app automatically retries `/api/health` every `4s` during cold starts and pings `/api/health` every `4 minutes` while open.
- **External Scheduled Ping**: [`.github/workflows/keep-awake.yml`](.github/workflows/keep-awake.yml) pings `RENDER_HEALTH_URL` every `10 minutes`. In GitHub **Repo Settings → Secrets and variables → Actions → Variables**, add `RENDER_HEALTH_URL` = `https://<your-render-service>.onrender.com/api/health` (or add that URL to a free monitor like UptimeRobot).
- **Backend Self-Ping**: When `RENDER_EXTERNAL_URL` (set automatically by Render) or `KEEP_ALIVE_URL` is present, [backend/main.py](backend/main.py) also schedules a background `/api/health` ping every `KEEP_ALIVE_INTERVAL_SECONDS` (`600s` default).

<br />

<img src="assets/divider.svg" alt="Animated gradient divider" width="100%" />

## Limitations & Future Improvements

- **Visible Expressions vs. Internal Emotion**: Outputs represent pattern probabilities over visible facial configurations in FER-2013—never psychological or internal emotional measurements.
- **Dataset Constraints**: `48 × 48` grayscale inputs and severe class imbalance (`436` `disgust` vs. `7,215` `happy` training images) bound baseline accuracy.
- **Face Detector Scope**: Haar Cascades prefer front-facing, well-lit faces; upgrading to MediaPipe, YuNet, or RetinaFace and GPU-trained deeper residual architectures is a natural next step.
