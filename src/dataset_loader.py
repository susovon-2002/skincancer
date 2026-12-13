"""Locate extracted HAM10000 data and inspect ZIPs without extracting them."""
from __future__ import annotations
from pathlib import Path
import zipfile
import pandas as pd
from .config import ROOT, DATA_ROOT


def find_metadata(root: Path = ROOT) -> Path | None:
    for p in root.rglob("HAM10000_metadata.csv"):
        if ".venv" not in p.parts and "site-packages" not in p.parts:
            return p
    return None


def find_archives(root: Path = ROOT) -> list[Path]:
    return sorted(root.glob("*.zip"))


def inspect_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        names = [i.filename for i in z.infolist()]
        metadata = next((n for n in names if Path(n).name.lower() == "ham10000_metadata.csv"), None)
        image_names = [n for n in names if Path(n).suffix.lower() in {".jpg", ".jpeg"}]
        ids = [Path(n).stem for n in image_names]
        return {"archive": str(path), "metadata_entry": metadata, "jpg_entries": len(image_names),
                "unique_jpg_ids": len(set(ids)), "duplicate_id_entries": len(ids) - len(set(ids)),
                "image_folders": sorted({str(Path(n).parent) for n in image_names})}


def safe_extract(path: Path, destination: Path = DATA_ROOT) -> int:
    """Extract only original images and metadata; reject traversal and never overwrite."""
    destination = destination.resolve()
    count = 0
    seen_images: dict[str, tuple[int, int]] = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = Path(info.filename)
            if info.is_dir(): continue
            if name.suffix.lower() not in {".jpg", ".jpeg", ".csv"}: continue
            # Exclude the derived hmnist pixel tables; retain only source metadata and images.
            if name.suffix.lower() == ".csv" and name.name.lower() != "ham10000_metadata.csv": continue
            if name.suffix.lower() in {".jpg", ".jpeg"}:
                image_key = name.stem.casefold() + name.suffix.casefold()
                signature = (info.file_size, info.CRC)
                if image_key in seen_images:
                    if seen_images[image_key] == signature:
                        continue  # Identical duplicate member; write the source image once.
                    # Preserve a conflicting same-ID member under a distinct, auditable path.
                    name = Path("_archive_conflicts") / f"{name.stem}_{info.CRC:08x}{name.suffix.lower()}"
                else:
                    seen_images[image_key] = signature
            elif name.name.lower() == "ham10000_metadata.csv":
                name = Path("HAM10000_metadata.csv")
            if name.parts and name.parts[0].lower() in {"ham10000_images_part_1", "ham10000_images_part_2"}:
                name = Path(name.parts[0].lower()) / Path(*name.parts[1:])
            target = (destination / name).resolve()
            if destination not in target.parents:
                raise ValueError(f"Unsafe archive path: {info.filename}")
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite existing file: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("xb") as dst:
                import shutil
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            count += 1
    return count


def read_metadata(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"image_id", "lesion_id", "dx"}
    missing = required - set(df.columns)
    if missing: raise ValueError(f"Metadata missing required columns: {sorted(missing)}")
    return df
