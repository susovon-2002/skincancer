"""Validation-only selection of probability blends across production candidates."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,balanced_accuracy_score,recall_score
from .config import ROOT,MODELS,RESULTS,CLASS_CODES
from .model_registry import register_candidate


def _metrics(labels,probabilities):
    predicted=np.asarray(CLASS_CODES)[probabilities.argmax(axis=1)]
    recall=recall_score(labels,predicted,labels=list(CLASS_CODES),average=None,zero_division=0)
    return {"macro_f1":float(f1_score(labels,predicted,labels=list(CLASS_CODES),average="macro",zero_division=0)),
            "balanced_accuracy":float(balanced_accuracy_score(labels,predicted)),
            "melanoma_sensitivity":float(recall[CLASS_CODES.index("mel")]),
            "per_class_recall":{c:float(v) for c,v in zip(CLASS_CODES,recall)}}


def build_ml_ensemble() -> dict:
    registry_path=MODELS/"registry"/"model_registry.json"
    if not registry_path.exists(): raise FileNotFoundError("Production model registry is missing.")
    registry=json.loads(registry_path.read_text(encoding="utf-8")); candidates=[]
    for name,candidate in registry.get("candidates",{}).items():
        pred_path=RESULTS/"predictions"/f"validation_{name}.npz"
        if not pred_path.exists(): continue
        saved=np.load(pred_path); probs=np.asarray(saved["probabilities"],dtype=float)
        calibration=candidate.get("calibration")
        if calibration and (MODELS/calibration).exists():
            from .calibration import apply_temperature
            temperature=json.loads((MODELS/calibration).read_text(encoding="utf-8"))["temperature"]
            probs=apply_temperature(probs,temperature)
        if probs.ndim==2 and probs.shape[1]==7:
            candidates.append((name,candidate,probs))
    if len(candidates)<2:
        return {"selected":"single model","reason":"Fewer than two validation prediction files are available; no ensemble built."}
    candidates.sort(key=lambda item:(item[1].get("metrics",{}).get("macro_f1",-1),
                                     item[1].get("metrics",{}).get("balanced_accuracy",-1)),reverse=True)
    labels=pd.read_csv(ROOT/"dataset"/"splits"/"validation.csv").dx.to_numpy()
    best_single=(candidates[0][0],candidates[0][1].get("metrics",{}))
    best_blend=None; trials={}
    for count in range(2,min(4,len(candidates))+1):
        subset=candidates[:count]
        probabilities=np.mean([item[2] for item in subset],axis=0)
        metrics=_metrics(labels,probabilities); names=[item[0] for item in subset]
        trials[f"top_{count}_uniform"]={"members":names,**metrics}
        score=(metrics["macro_f1"],metrics["balanced_accuracy"])
        if best_blend is None or score>(best_blend[0],best_blend[1]):
            best_blend=(score[0],score[1],names,metrics,probabilities)
    if (best_blend[0],best_blend[1]) <= (best_single[1].get("macro_f1",-1),best_single[1].get("balanced_accuracy",-1)):
        return {"selected":"single model","name":best_single[0],"reason":"No tested uniform blend improved validation macro F1 and balanced accuracy.","blend_candidates":trials}
    member_map=registry["candidates"]
    from .calibration import fit_temperature
    temperature=fit_temperature(best_blend[4],labels,tuple(CLASS_CODES))
    out=MODELS/"ensemble"; out.mkdir(parents=True,exist_ok=True)
    calibration_path=out/"ensemble.temperature.json"
    calibration={"method":"scalar temperature scaling","fit_split":"validation",
                 "class_order":list(CLASS_CODES),"temperature":temperature}
    calibration_path.write_text(json.dumps(calibration,indent=2),encoding="utf-8")
    artifact={"kind":"probability_ensemble","selected_on":"validation only","class_order":list(CLASS_CODES),
              "members":[{"name":name,"path":member_map[name]["path"],"kind":member_map[name]["kind"],"weight":1/len(best_blend[2])} for name in best_blend[2]],
              "validation_metrics":best_blend[3],"calibration":"ensemble/ensemble.temperature.json",
              "blend_candidates":trials}
    path=out/"ensemble.json"; path.write_text(json.dumps(artifact,indent=2),encoding="utf-8")
    register_candidate("ensemble","ensemble",path,best_blend[3],
                       calibration_path.relative_to(MODELS).as_posix())
    return {"selected":"ensemble","artifact":str(path),**artifact}
