"""Compare a few probability blends using the validation partition only."""
import json
from pathlib import Path
from src.ensemble import build_ml_ensemble


if __name__ == "__main__":
    result=build_ml_ensemble()
    output=Path("results/metrics/ensemble_selection.json"); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
