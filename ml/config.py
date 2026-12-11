"""Central configuration and path constants for the Facial Emotion Recognition ML pipeline."""

from pathlib import Path
import os

# Resolve project root dynamically so no local absolute paths are hardcoded.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Dataset directories (existing FER-2013 folder structure is preserved untouched).
DATA_DIR: Path = PROJECT_ROOT / "Data"
TRAIN_DIR: Path = DATA_DIR / "train"
TEST_DIR: Path = DATA_DIR / "test"

# Model and artifact directories.
MODELS_DIR: Path = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / "emotion_model.keras"
MOBILENET_MODEL_PATH: Path = MODELS_DIR / "mobilenetv2_experiment.keras"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
GRAPHS_DIR: Path = RESULTS_DIR / "graphs"
CACHE_DIR: Path = RESULTS_DIR / "cache"
DEFAULT_CACHE_PATH: Path = CACHE_DIR / "fer2013_uint8.npz"

# Keep Matplotlib and Keras caches local to the workspace so restricted environments stay clean.
(CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "keras").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("KERAS_HOME", str(CACHE_DIR / "keras"))

DATASET_SUMMARY_PATH: Path = RESULTS_DIR / "dataset_summary.json"
TRAINING_HISTORY_PATH: Path = RESULTS_DIR / "training_history.json"
CLASSIFICATION_REPORT_PATH: Path = RESULTS_DIR / "classification_report.json"
CONFUSION_MATRIX_PATH: Path = RESULTS_DIR / "confusion_matrix.png"
PER_CLASS_METRICS_PATH: Path = GRAPHS_DIR / "per_class_metrics.png"

# Canonical emotion label order matching alphabetical folder names in Data/train and Data/test.
EMOTION_LABELS: list[str] = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

LABEL_TO_INDEX: dict[str, int] = {
    label: idx for idx, label in enumerate(EMOTION_LABELS)
}
INDEX_TO_LABEL: dict[int, str] = {
    idx: label for idx, label in enumerate(EMOTION_LABELS)
}

# Image geometry and split parameters.
IMAGE_HEIGHT: int = 48
IMAGE_WIDTH: int = 48
IMAGE_CHANNELS: int = 1
INPUT_SHAPE: tuple[int, int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
NUM_CLASSES: int = len(EMOTION_LABELS)

VALIDATION_SPLIT: float = 0.15
RANDOM_SEED: int = 42

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)


def ensure_project_directories() -> None:
    """Create output directories for models, graphs, and optional cache if absent."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
