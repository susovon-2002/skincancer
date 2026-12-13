"""Transparent evidence summary; no disease similarity score or score adjustment."""
from __future__ import annotations

import numpy as np

from src.config import CLASS_CODES, CLASS_NAMES
from src.structured_findings import findings_from_exam, validate_findings


def summarize_result(exam: dict, evaluation: dict | None = None) -> dict:
    result=exam.get("result") or {}; probs=result.get("probabilities") or {}
    ranked=sorted(((c,float(probs.get(c,0.0))) for c in CLASS_CODES),key=lambda x:x[1],reverse=True)
    unc=result.get("uncertainty_details") or {}; comparison=exam.get("comparison")
    raw=np.clip([score for _,score in ranked],1e-12,1)
    entropy=float(unc.get("entropy",-(raw*np.log(raw)).sum()))
    margin=float(unc.get("top_two_margin",ranked[0][1]-ranked[1][1] if len(ranked)>1 else 0))
    explanation=exam.get("explanation")
    return {"primary_code":result.get("predicted_code"),"primary_name":CLASS_NAMES.get(result.get("predicted_code"),"Unavailable"),
        "primary_score":result.get("probability"),"alternatives":[{"code":c,"name":CLASS_NAMES[c],"score":p} for c,p in ranked[1:3]],
        "all_scores":[{"code":c,"name":CLASS_NAMES[c],"score":p} for c,p in ranked],
        "rejected":bool(result.get("uncertain")),"uncertainty":unc,"entropy":entropy,"margin":margin,
        "calibration_status":result.get("calibration_status","Unavailable"),"model_name":result.get("model_name","Unavailable"),
        "inference_seconds":result.get("elapsed_seconds"),"agreement":comparison.get("agreement_count") if comparison else None,
        "agreement_model_count":comparison.get("model_count") if comparison else None,
        "explanation_available":bool(explanation),"explanation_model":explanation.get("model") if explanation else None,
        "evaluation_available":bool((evaluation or {}).get("available")),
        "reported_history":exam.get("patient_history") or {},
        "image_quality":exam.get("quality") or {},"segmentation":exam.get("segmentation") or {},
        "morphology":(exam.get("segmentation") or {}).get("descriptors") or {},
        "color_texture":exam.get("color_texture") or {},
        "findings":findings_from_exam(exam)}


def validate_reasoning(reasoning: dict) -> list[str]:
    errors=validate_findings(reasoning.get("findings",[]))
    result={"result":{"predicted_code":reasoning.get("primary_code"),"probability":reasoning.get("primary_score"),
                       "uncertainty_details":reasoning.get("uncertainty"),"model_name":reasoning.get("model_name")},
            "quality":reasoning.get("image_quality"),"segmentation":{"descriptors":reasoning.get("morphology")},
            "color_texture":reasoning.get("color_texture"),"explanation":{"model":reasoning.get("explanation_model")} if reasoning.get("explanation_available") else None}
    if reasoning.get("primary_code") not in CLASS_CODES: errors.append("primary prediction is not in the seven-class mapping")
    scores=reasoning.get("all_scores",[])
    if len(scores)!=7 or not np.isclose(sum(float(x["score"]) for x in scores),1.0,atol=1e-5): errors.append("seven-class scores are missing or not normalized")
    return errors
