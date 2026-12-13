"""Versioned production model registry selected from validation metrics only."""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone
from .config import MODELS, CLASS_CODES

REGISTRY_PATH=MODELS/"registry"/"model_registry.json"


def register_candidate(name: str, kind: str, artifact: Path, metrics: dict,
                       calibration: str | None = None) -> dict:
    REGISTRY_PATH.parent.mkdir(parents=True,exist_ok=True)
    if REGISTRY_PATH.exists():
        registry=json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    else:
        registry={"project":"DermaScan AI","class_order":list(CLASS_CODES),"candidates":{}}
    rel=artifact.resolve().relative_to(MODELS.resolve()).as_posix()
    registry.setdefault("candidates",{})[name]={"kind":kind,"path":rel,"metrics":metrics,
        "calibration":calibration,"trained_at":datetime.now(timezone.utc).isoformat()}
    candidates=registry["candidates"]
    eligible={n:c for n,c in candidates.items() if c.get("metrics",{}).get("macro_f1") is not None}
    if eligible:
        best=max(eligible,key=lambda n:(eligible[n]["metrics"].get("macro_f1",-1),
                                        eligible[n]["metrics"].get("balanced_accuracy",-1),
                                        eligible[n]["metrics"].get("melanoma_sensitivity",-1)))
        registry["selected_model"]={"name":best,**eligible[best]}
    registry.update(production_artifacts_available=bool(eligible),selection_metric="validation macro F1",
                    final_test_evaluated=False)
    tmp=REGISTRY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(registry,indent=2),encoding="utf-8")
    tmp.replace(REGISTRY_PATH)
    import pandas as pd
    rows=[{"name":name,"kind":item.get("kind"),"artifact":item.get("path"),**item.get("metrics",{})}
          for name,item in candidates.items()]
    if rows:
        leaderboard=Path(__file__).resolve().parents[1]/"results"/"metrics"/"validation_leaderboard.csv"
        leaderboard.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).sort_values(["macro_f1","balanced_accuracy"],ascending=False).to_csv(leaderboard,index=False)
    return registry
