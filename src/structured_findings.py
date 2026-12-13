"""Traceable findings used by the local interpretation and report layers."""
from __future__ import annotations


def finding(finding_id: str, value, unit: str, source_module: str,
            interpretation: str, limitations: str, *, source_model: str | None = None,
            available: bool | None = None, evidence_type: str = "measured_image_feature") -> dict:
    if available is None:
        available=value is not None
    return {"finding_id":finding_id,"value":value,"unit":unit,"source_module":source_module,
            "source_model":source_model,"data_availability":"available" if available else "unavailable",
            "evidence_type":evidence_type,"interpretation":interpretation,"limitations":limitations}


def findings_from_exam(exam: dict) -> list[dict]:
    result=exam.get("result") or {}; quality=exam.get("quality") or {}; seg=exam.get("segmentation") or {}
    desc=seg.get("descriptors") or {}; feat=exam.get("color_texture") or {}; explanation=exam.get("explanation")
    model=result.get("model_name")
    items=[
        finding("model_primary_category",result.get("predicted_code"),"HAM10000 label","src.inference","The label ranked highest among the production model's seven outputs.","It is a research model output, not a diagnosis.",source_model=model,evidence_type="model_prediction"),
        finding("model_score",result.get("probability"),"fraction","src.inference","Score assigned to the top-ranked class for this image.","Not image accuracy or personal disease probability.",source_model=model,evidence_type="model_prediction"),
        finding("model_uncertainty",result.get("uncertainty_details"),"configured statistics","src.uncertainty","Existing rejection logic evaluated these model scores.","Thresholds are unchanged; the result is not clinical uncertainty assessment.",source_model=model,evidence_type="model_prediction"),
        finding("image_quality",quality or None,"heuristic pixel measures","src.image_analysis","Computed technical image indicators.","These do not establish dermoscopic suitability or clinical significance."),
        finding("experimental_segmentation",desc or None,"pixel measurements","src.image_analysis","Computed only when the experimental mask passed its checks.","The contour can include non-lesion structures and is not a verified boundary; no physical scale."),
        finding("experimental_color",{k:feat.get(k) for k in ("rgb_mean","rgb_std","dominant_palette","region_scope")} if feat else None,"RGB values and pixel fractions","src.image_analysis","Mathematical color summaries from the stated image region.","These are not recognized clinical colors or diagnoses."),
        finding("experimental_texture",feat.get("texture") if feat else None,"GLCM statistics","src.image_analysis","Calculated texture statistics from the image array.","They do not identify histologic structures."),
        finding("explainability",{"model":explanation.get("model"),"target":explanation.get("target")} if explanation else None,"heatmap visualization","src.gradcam","A saved neural model produced a class-conditioned heatmap.","A heatmap shows model sensitivity, not causal evidence, lesion pathology, or correctness.",source_model=explanation.get("model") if explanation else None,evidence_type="explainability_result"),
    ]
    history=exam.get("patient_history") or {}
    if history:
        items.append(finding("patient_reported_history",history,"self-reported fields","local Streamlit form","These entries were provided by the user and were not used by the image classifier.","Not independently verified; missing fields remain unknown.",evidence_type="patient_reported_information"))
    test_metrics=exam.get("report_evaluation")
    if test_metrics:
        items.append(finding("historical_test_evaluation",test_metrics,"held-out image metrics","results/metrics/test_metrics.json","Stored cohort-level evaluation metrics.","Applies to the saved test cohort, not the current image.",source_model=test_metrics.get("model"),evidence_type="historical_evaluation_metric"))
    return items


def validate_findings(items: list[dict]) -> list[str]:
    required={"finding_id","value","unit","source_module","source_model","data_availability","evidence_type","interpretation","limitations"}
    errors=[]
    seen=set()
    for index,item in enumerate(items):
        missing=required-set(item)
        if missing: errors.append(f"finding[{index}] missing fields: {', '.join(sorted(missing))}")
        if item.get("finding_id") in seen: errors.append(f"duplicate finding id: {item.get('finding_id')}")
        seen.add(item.get("finding_id"))
        if item.get("data_availability")=="available" and item.get("value") is None:
            errors.append(f"{item.get('finding_id')} is marked available with no value")
        if item.get("data_availability")=="unavailable" and item.get("value") is not None:
            errors.append(f"{item.get('finding_id')} is marked unavailable with a value")
    return errors
