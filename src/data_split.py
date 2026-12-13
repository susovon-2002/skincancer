"""Lesion and duplicate connected-component grouping and leakage-safe splits."""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from .config import CLASS_CODES, SEED, SPLIT_ROOT


def assign_groups(df: pd.DataFrame) -> pd.Series:
    """Union lesion IDs and known duplicate groups into indivisible split groups."""
    parents = list(range(len(df)))
    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]; x = parents[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parents[rb] = ra
    seen = {}
    for col in ("image_id", "lesion_id", "sha256", "duplicate_group", "phash_group"):
        if col not in df: continue
        for i, value in enumerate(df[col].fillna("").astype(str)):
            if not value or value.lower() == "nan": continue
            key = (col, value)
            if key in seen: union(i, seen[key])
            else: seen[key] = i
    return pd.Series([f"g{find(i)}" for i in range(len(df))], index=df.index)


def leakage_safe_split(df: pd.DataFrame, output: Path = SPLIT_ROOT, seed: int = SEED) -> dict[str, pd.DataFrame]:
    required = {"image_id", "dx"}
    if not required.issubset(df): raise ValueError(f"Missing columns: {sorted(required - set(df))}")
    data = df[df.dx.isin(CLASS_CODES)].copy().reset_index(drop=True)
    data["split_group"] = assign_groups(data).to_numpy()
    # Nested folds give approximately 71/14/14 while preserving indivisible groups.
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(outer.split(data, data.dx, data.split_group))
    trainval = data.iloc[trainval_idx].reset_index(drop=True)
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + 1)
    train_idx, val_idx = next(inner.split(trainval, trainval.dx, trainval.split_group))
    parts = {"train": trainval.iloc[train_idx].copy(), "validation": trainval.iloc[val_idx].copy(), "test": data.iloc[test_idx].copy()}
    sets = {k: set(v.split_group) for k, v in parts.items()}
    if any(sets[a] & sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise AssertionError("Split group leakage detected")
    output.mkdir(parents=True, exist_ok=True)
    summary = {"seed": seed, "group_column": "split_group", "patient_ids_available": False,
               "patient_independence_guaranteed": False, "partitions": {}}
    for name, part in parts.items():
        part.to_csv(output / f"{name}.csv", index=False)
        summary["partitions"][name] = {"rows": len(part), "groups": int(part.split_group.nunique()),
                                       "class_counts": part.dx.value_counts().to_dict()}
    (output / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return parts
