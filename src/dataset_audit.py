"""Dataset validation and audit artifact generation."""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from .config import CLASS_CODES, CLASS_NAMES, DATA_ROOT, RESULTS
from .dataset_loader import find_metadata, read_metadata
from .duplicate_detection import sha256_file, perceptual_hash, hamming_distance


def audit_dataset(root: Path = DATA_ROOT, results: Path = RESULTS, near_distance: int = 4) -> dict:
    metadata_path = find_metadata(root)
    if metadata_path is None:
        raise FileNotFoundError(f"HAM10000_metadata.csv not found under {root}. Extract the archive with prepare_data.py --extract.")
    meta = read_metadata(metadata_path)
    images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
    by_id: dict[str, list[Path]] = {}
    for p in images: by_id.setdefault(p.stem, []).append(p)
    rows, invalid, duplicate_rows = [], [], []
    exact, phashes = {}, {}
    for image_id, copies in by_id.items():
        for p in copies:
            try:
                digest = sha256_file(p)
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im)
                    width, height, mode, fmt = im.width, im.height, im.mode, im.format
                    im.verify()
                ph = perceptual_hash(p)
                exact.setdefault(digest, []).append((image_id, p))
                phashes[image_id] = ph
                rows.append({"image_id": image_id, "image_path": p.resolve().as_posix(), "sha256": digest,
                             "phash": f"{ph:016x}", "width": width, "height": height, "mode": mode, "format": fmt})
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                invalid.append({"image_id": image_id, "image_path": str(p), "reason": str(exc)})
        if len(copies) > 1:
            duplicate_rows.extend({"image_id": image_id, "image_path": str(p), "duplicate_type": "repeated_image_id"} for p in copies)
    image_df = pd.DataFrame(rows)
    meta["image_id"] = meta.image_id.astype(str)
    merged = meta.merge(image_df.sort_values("image_path").drop_duplicates("image_id"), on="image_id", how="left", indicator=True)
    known = set(CLASS_CODES)
    bad_labels = merged[~merged.dx.isin(known)]
    missing = merged[merged._merge != "both"]
    missing_metadata = sorted(set(by_id) - set(meta.image_id))
    # Exact duplicate hashes and near duplicates are reported separately. Pairwise hash check is small at 10k.
    exact_image_ids = {}
    for digest, items in exact.items():
        ids = sorted({i for i, _ in items})
        if len(ids) > 1:
            for i in ids: exact_image_ids[i] = digest
            duplicate_rows.extend({"image_id": i, "sha256": digest, "duplicate_type": "exact_sha256"} for i in ids)
    ph_items = list(phashes.items()); near_pairs = []
    # For distance <= 4, five disjoint bit segments guarantee at least one exact segment match.
    buckets: dict[tuple[int, int], list[tuple[str, int]]] = {}
    segments = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    for image_id, value in ph_items:
        for index, (shift, width) in enumerate(segments):
            buckets.setdefault((index, (value >> shift) & ((1 << width) - 1)), []).append((image_id, value))
    seen_pairs = set()
    for bucket in buckets.values():
        for i, (a, ha) in enumerate(bucket):
            for b, hb in bucket[i + 1:]:
                if a != b and hamming_distance(ha, hb) <= near_distance:
                    pair = tuple(sorted((a, b)))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair); near_pairs.append({"image_id_a": pair[0], "image_id_b": pair[1], "hamming_distance": hamming_distance(ha, hb)})
    # Connected components from perceptual-hash pairs become split groups.
    near_parent = {i: i for i in phashes}
    def near_find(i):
        while near_parent[i] != i:
            near_parent[i] = near_parent[near_parent[i]]; i = near_parent[i]
        return i
    for pair in near_pairs:
        a, b = pair["image_id_a"], pair["image_id_b"]
        ra, rb = near_find(a), near_find(b)
        if ra != rb: near_parent[rb] = ra
    duplicate_rows.extend({**pair, "duplicate_type": "perceptual_near"} for pair in near_pairs)
    near_groups = {i: f"near{near_find(i)}" for i in near_parent}
    metadata_label_counts = meta.groupby("image_id").dx.nunique(dropna=True)
    conflict_label_ids = set(metadata_label_counts[metadata_label_counts > 1].index)
    results.mkdir(parents=True, exist_ok=True)
    meta[meta.image_id.isin(conflict_label_ids)].to_csv(results / "conflicting_labels.csv", index=False)
    conflicting_file_ids = {image_id for image_id, copies in by_id.items()
                            if len({sha256_file(p) for p in copies if p.exists()}) > 1}
    merged["metadata_conflict"] = merged.image_id.isin(conflict_label_ids)
    merged["conflicting_image_copies"] = merged.image_id.isin(conflicting_file_ids)
    merged["exact_duplicate_group"] = merged.image_id.map(exact_image_ids).fillna("")
    merged["phash_group"] = merged.image_id.map(near_groups).fillna("")
    results.mkdir(parents=True, exist_ok=True)
    merged.to_csv(results / "clean_dataset_manifest.csv", index=False)
    merged.groupby("dx", dropna=False).size().rename("count").to_csv(results / "class_distribution.csv")
    pd.DataFrame(duplicate_rows, columns=["duplicate_type","image_id","image_path","sha256","image_id_a","image_id_b","hamming_distance"]).to_csv(results / "duplicate_images.csv", index=False)
    pd.DataFrame(invalid, columns=["image_id","image_path","reason"]).to_csv(results / "invalid_images.csv", index=False)
    audit = {"metadata_path": str(metadata_path), "metadata_rows": len(meta), "unique_image_ids": len(by_id),
             "image_file_count": len(images), "valid_image_files": len(rows), "invalid_image_files": len(invalid),
             "missing_images": int(len(missing)), "images_without_metadata": len(missing_metadata),
             "invalid_label_rows": int(len(bad_labels)), "duplicate_metadata_rows": int(meta.duplicated().sum()),
             "duplicate_image_id_rows": int(meta.image_id.duplicated().sum()), "exact_duplicate_groups": sum(len(v) > 1 for v in exact.values()),
             "conflicting_label_image_ids": len(conflict_label_ids), "conflicting_file_image_ids": len(conflicting_file_ids),
             "near_duplicate_pairs": len(near_pairs), "patient_ids_available": "patient_id" in meta.columns,
             "class_counts": meta.dx.value_counts(dropna=False).to_dict(), "expected_classes_missing": sorted(known - set(meta.dx.dropna())),
             "image_dimensions": image_df[["width", "height"]].describe().to_dict() if len(image_df) else {},
             "missing_demographics": {c: int(meta[c].isna().sum()) for c in ("age", "sex", "localization") if c in meta}}
    pd.DataFrame([{"metric": key, "value": json.dumps(value, default=str) if isinstance(value, (dict, list)) else value}
                  for key, value in audit.items()]).to_csv(results / "dataset_summary.csv", index=False)
    (results / "dataset_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    return audit
