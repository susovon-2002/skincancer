"""Print local Python, hardware, dependency, and dataset discovery status."""
import json
from pathlib import Path
from src.hardware import detect_hardware
from src.dataset_loader import find_archives, find_metadata, inspect_zip
from src.config import ROOT


def main():
    report = {"hardware": detect_hardware(ROOT), "metadata": str(find_metadata(ROOT)) if find_metadata(ROOT) else None,
              "archives": [inspect_zip(p) for p in find_archives(ROOT)]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
