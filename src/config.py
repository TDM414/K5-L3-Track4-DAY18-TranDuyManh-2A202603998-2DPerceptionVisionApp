"""Shared configuration for RiftWeaver 2D Perception Vision App."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES: dict[int, str] = {
    0: "aim_pinch",
    1: "tear_open",
    2: "seal_fist",
}

# BGR colors for visualization and label inspection
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (255, 210, 60),   # cyan-amber
    1: (130, 255, 160),  # jade green
    2: (95, 95, 255),    # crimson-coral
}

RAW_DIR = ROOT / "data_raw"
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
ASSETS_DIR = ROOT / "assets"

MODEL_PATH = MODELS_DIR / "final.pt"
CONF_PATH = MODELS_DIR / "conf.txt"
TRAIN_LOG_PATH = DOCS_DIR / "train-log.csv"
VAL_SWEEP_PATH = DOCS_DIR / "val-threshold-sweep.txt"
TEST_METRICS_PATH = DOCS_DIR / "test-metrics.txt"
DATASET_SUMMARY_PATH = DOCS_DIR / "dataset-summary.txt"
ERRORS_DIR = DOCS_DIR / "errors"

# RiftWeaver temporal hysteresis & smoothing defaults
N_OPEN = 4
N_CLOSE = 4
M_LOST = 12
EMA_ALPHA = 0.25
DEFAULT_CONF = 0.45
