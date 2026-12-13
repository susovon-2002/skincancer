"""Shared class definitions and project configuration."""
from __future__ import annotations

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "dataset" / "HAM10000"
SPLIT_ROOT = ROOT / "dataset" / "splits"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CLASS_NAMES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}
CLASS_CODES = tuple(CLASS_NAMES)
SEED = 42


def write_class_mapping(path: Path | None = None) -> Path:
    target = path or ROOT / "models" / "registry" / "class_mapping.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"classes": CLASS_NAMES, "order": list(CLASS_CODES)}, indent=2), encoding="utf-8")
    return target
