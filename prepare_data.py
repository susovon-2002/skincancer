"""Inspect/extract HAM10000, audit image files, and create leakage-safe splits."""
import argparse
from pathlib import Path
from src.config import ROOT, DATA_ROOT, RESULTS, write_class_mapping
from src.dataset_loader import find_archives, find_metadata, inspect_zip, safe_extract
from src.dataset_audit import audit_dataset
from src.data_split import leakage_safe_split
from src.hardware import detect_hardware
from src.eda import generate_eda
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true", help="Safely extract source JPGs and metadata from the discovered ZIP")
    parser.add_argument("--archive", type=Path, help="ZIP path; defaults to the first workspace ZIP")
    parser.add_argument("--destination", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    archive = args.archive or (find_archives(ROOT)[0] if find_archives(ROOT) else None)
    if args.extract:
        if archive is None: raise FileNotFoundError("No ZIP archive found. Expected archive (3).zip or pass --archive PATH")
        print("Archive contents:", inspect_zip(archive))
        print("Extracting original JPGs and HAM10000_metadata.csv; derived HMNIST CSVs are excluded.")
        print("Files extracted:", safe_extract(archive, args.destination))
    metadata = find_metadata(args.destination)
    if metadata is None:
        if archive: print("Dataset remains compressed:", inspect_zip(archive))
        print(f"Metadata not found under {args.destination}. Run `python prepare_data.py --extract` to extract and audit the archive.")
        return
    write_class_mapping()
    report = audit_dataset(args.destination, RESULTS)
    manifest = pd.read_csv(RESULTS / "clean_dataset_manifest.csv")
    # Keep metadata rows with usable labels and valid image paths; exclusions remain documented in audit outputs.
    valid = manifest[(manifest["_merge"] == "both") & manifest["image_path"].notna() & manifest["dx"].notna()
                     & ~manifest["metadata_conflict"] & ~manifest["conflicting_image_copies"]].copy()
    parts = leakage_safe_split(valid)
    charts = generate_eda()
    print(f"Audit complete: {report['valid_image_files']} valid image files; {len(valid)} manifest records; splits: { {k:len(v) for k,v in parts.items()} }")
    print(f"Generated {len(charts)} static EDA charts under results/charts.")
    print("Patient-level independence is unavailable for HAM10000 without verified patient identifiers.")


if __name__ == "__main__": main()
