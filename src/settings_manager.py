"""Small JSON-backed user preferences kept separate from model artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from src.config import ROOT

SETTINGS_PATH = ROOT / "results" / "upgrade_v2" / "settings.json"
DEFAULTS = {"theme": "Light", "chart_palette": "teal", "default_model": "Automatic best available",
            "heatmap_opacity": 0.45, "heatmap_colormap": "jet", "preview_width": 520,
            "report_format": "PDF", "save_history": False, "include_uploads_in_reports": False,
            "developer_diagnostics": False, "language": "English", "save_case_history": False,
            "save_examination_images": False, "retention_days": 0}


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    if not path.exists(): return DEFAULTS.copy()
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}
    except (OSError, json.JSONDecodeError):
        return DEFAULTS.copy()


def save_settings(settings: dict, path: Path = SETTINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {key: settings.get(key, value) for key, value in DEFAULTS.items()}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    temp.replace(path)
