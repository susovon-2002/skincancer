"""Exact-file matching against the local HAM10000 metadata and image files."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.config import DATA_ROOT


@lru_cache(maxsize=2)
def _metadata_index(metadata_path: str, manifest_path: str) -> dict[str, dict]:
    metadata = pd.read_csv(metadata_path, dtype={"image_id": str, "lesion_id": str})
    manifest = pd.read_csv(manifest_path, dtype={"image_id": str, "sha256": str, "image_path": str})
    manifest = manifest[["image_id", "image_path", "sha256", "metadata_conflict"]]
    merged = metadata.merge(manifest, on="image_id", how="inner", validate="one_to_one")
    output = {}
    for row in merged.to_dict("records"):
        image_id = str(row["image_id"])
        path = Path(str(row["image_path"]))
        output[image_id] = {
            "image_id": image_id,
            "lesion_id": None if pd.isna(row.get("lesion_id")) else str(row.get("lesion_id")),
            "dx": None if pd.isna(row.get("dx")) else str(row.get("dx")),
            "age": None if pd.isna(row.get("age")) else float(row.get("age")),
            "sex": None if pd.isna(row.get("sex")) else str(row.get("sex")),
            "localization": None if pd.isna(row.get("localization")) else str(row.get("localization")),
            "dx_type": None if pd.isna(row.get("dx_type")) else str(row.get("dx_type")),
            "sha256": str(row.get("sha256", "")).lower(),
            "path": path,
            "metadata_conflict": bool(row.get("metadata_conflict", False)),
        }
    return output


def match_ham10000_metadata(image_bytes: bytes, filename: str,
                           data_root: Path = DATA_ROOT) -> dict | None:
    """Return metadata only when the upload exactly matches a local dataset file.

    Filename alone is insufficient: bytes must hash to the locally audited file.
    Diagnosis metadata remains in a distinct ``dx`` field and is never an input to
    prediction.
    """
    metadata_path = data_root / "HAM10000_metadata.csv"
    manifest_path = data_root.parent.parent / "results" / "clean_dataset_manifest.csv"
    if not metadata_path.is_file() or not manifest_path.is_file():
        return None
    image_id = Path(str(filename)).stem
    try:
        record = _metadata_index(str(metadata_path.resolve()), str(manifest_path.resolve())).get(image_id)
    except (OSError, ValueError, KeyError, pd.errors.ParserError, pd.errors.MergeError):
        return None
    if not record or record["metadata_conflict"]:
        return None
    if sha256(image_bytes).hexdigest().lower() != record["sha256"]:
        return None
    image_path = record["path"]
    try:
        if not image_path.is_file() or sha256(image_path.read_bytes()).hexdigest().lower() != record["sha256"]:
            return None
    except OSError:
        return None
    return {key: value for key, value in record.items() if key not in {"path", "sha256", "metadata_conflict"}} | {
        "match_method": "exact filename and SHA-256 match to local HAM10000 image",
        "ground_truth_is_prediction_input": False,
    }
