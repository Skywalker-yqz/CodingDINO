"""Filesystem configuration only; no changes to scoring algorithms."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REPOS = Path(os.environ.get("V2C_REPOS", str(ROOT / "repos")))
MODELS = Path(os.environ.get("V2C_MODELS", str(ROOT / "metric_models")))
FFMPEG = Path(os.environ.get("V2C_FFMPEG", "ffmpeg"))
