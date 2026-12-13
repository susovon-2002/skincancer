"""Fifteen-section point-by-point interpretation from recorded examination data."""
from __future__ import annotations

from datetime import datetime, timezone

from src.accuracy_explainer import explain_metric
from src.config import CLASS_NAMES
from src.uncertainty import summarize_uncertainty


UNKNOWN = {None, "", "unknown", "not reported", "unspecified"}
HISTORY_FIELDS = (
    ("anonymous_patient_id", "Anonymous patient ID"), ("age", "Age"), ("sex", "Sex"),
    ("location", "Anatomical lesion location"), ("duration", "Lesion duration"),
    ("size_changes", "Changes in lesion size"), ("shape_changes", "Changes in lesion shape"),
    ("color_changes", "Changes in lesion color"), ("bleeding", "Bleeding"),
    ("pain", "Pain"), ("itching", "Itching"), ("crusting", "Crusting"),
    ("ulceration", "Ulceration"), ("non_healing", "Non-healing lesion"),
    ("previous_skin_cancer", "Previous skin cancer history"),
    ("family_history", "Family history of skin cancer"), ("sun_exposure", "Sun exposure history"),
    ("prior_assessment", "Previous dermatologist assessment"), ("prior_biopsy", "Previous biopsy"),
    ("diameter_mm", "Reported lesion diameter"), ("additional_observations", "Additional observations"),
)


def _value(value, unit=""):
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        text = f"{value:.4g}"
    else:
        text = str(value)
    return f"{text} {unit}".strip()


def _reported(value) -> bool:
    return not (value is None or (isinstance(value, str) and value.strip().lower() in UNKNOWN))


def _confidence(result: dict) -> tuple[float, float]:
    u = result.get("uncertainty_details") or {}
    return float(u.get("top_two_margin", 0)), float(u.get("entropy", 0))


def history_items(history: dict | None) -> list[str]:
    """Readable history only; never generates chart data or derived symptoms."""
    history = history or {}
    items = []
    for key, label in HISTORY_FIELDS:
        value = history.get(key)
        if _reported(value):
            suffix = " mm (patient-reported)" if key == "diameter_mm" else ""
            items.append(f"{label}: {value}{suffix}")
    return items


def missing_information_items(history: dict | None) -> list[str]:
    """Text-only list of unanswered requested fields and unrecorded exam items."""
    history = history or {}
    requested = [(key, label) for key, label in HISTORY_FIELDS if key != "anonymous_patient_id"]
    unanswered = [f"{label}: Not reported." for key, label in requested if not _reported(history.get(key))]
    missing = unanswered or ["All requested patient history fields have been provided."]
    if not _reported(history.get("diameter_mm")):
        missing.append("Physical lesion diameter: Not provided; image scale calibration is unavailable.")
    else:
        missing.append("Image scale calibration: Not available; reported diameter is not an image-calibrated measurement.")
    missing.append("Professional examination: Not recorded by image analysis.")
    return missing


def build_report_sections(exam: dict, evaluation: dict, knowledge: dict,
                          error_analysis: dict | None = None) -> list[dict]:
    result = exam.get("result") or {}
    quality = exam.get("quality") or {}
    seg = exam.get("segmentation") or {}
    descriptor = seg.get("descriptors") or {}
    abcde = exam.get("abcde") or {}
    feat = exam.get("color_texture") or {}
    meta = exam.get("metadata") or result.get("upload_metadata") or {}
    history = exam.get("patient_history") or {}
    ham = exam.get("ham_metadata") or {}
    code = result.get("predicted_code")
    name = CLASS_NAMES.get(code, "Unavailable")
    top = result.get("top_three") or []
    margin, entropy = _confidence(result)
    full_metrics = evaluation.get("stored_metrics", {}) if evaluation.get("available") else {}
    e = error_analysis or {"available": False, "reason": "Disease-specific confusion analysis unavailable."}
    timestamp = result.get("timestamp_utc") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    alternatives = "; ".join(f"{CLASS_NAMES.get(x.get('code'), x.get('code'))} ({float(x.get('probability', 0)):.1%})" for x in top[1:3]) or "Unavailable"
    support = f"n={e.get('support')}" if e.get("available") else "Unavailable"
    disease_stats = (f"precision {_value(e.get('precision'))}; recall {_value(e.get('recall'))}; F1 {_value(e.get('f1'))}; "
                     f"specificity {_value(e.get('specificity'))}; support {support}" if e.get("available") else e.get("reason", "Unavailable"))
    comparison = exam.get("comparison") or {}
    agreement = (f"{comparison.get('agreement_count')} of {comparison.get('model_count')} compared outputs"
                 if comparison.get("agreement_count") is not None else "not calculated")
    confidence_threshold, margin_threshold, entropy_fraction = summarize_uncertainty.__defaults__
    patient_items = history_items(history) or ["No patient-reported history was provided."]
    missing_items = missing_information_items(history)
    actual_di = ham.get("dx")
    actual_code = str(actual_di).lower() if actual_di else ""
    ham_lines = ([f"Exact local dataset image match: {ham.get('image_id')} (SHA-256 and filename verified).",
                  f"Dataset lesion ID: {ham.get('lesion_id', 'Unavailable')}.",
                  f"Dataset age: {_value(ham.get('age'), 'years')}; sex: {ham.get('sex') or 'Unavailable'}; anatomical location: {ham.get('localization') or 'Unavailable'}.",
                  f"Dataset reference diagnosis method: {ham.get('dx_type', 'Unavailable')}.",
                  f"Dataset reference label: {CLASS_NAMES.get(actual_code, actual_code.upper() or 'Unavailable')} (ground truth; separate from model output)."] if ham else [
                  "No exact local HAM10000 image match was established; no dataset ground truth or demographic metadata is attached."])
    category_score = _value(result.get("probability"), "model score")
    precision = _value(e.get("precision")) if e.get("available") else "Unavailable"
    recall = _value(e.get("recall")) if e.get("available") else "Unavailable"
    f1 = _value(e.get("f1")) if e.get("available") else "Unavailable"
    class_metrics = evaluation.get("classification_report", {}).get(code, {}) if evaluation.get("available") and code else {}
    conclusion = [
        (f"Highest-scoring category: {name} ({str(code).upper()}); score {category_score}." if code else "Highest-scoring category: unavailable."),
        ("The configured uncertainty rule rejected reliable classification; this output remains tentative." if result.get("uncertain") else "The output was not rejected by the configured uncertainty rule; it is still not a diagnosis."),
        f"Meaning: {knowledge.get('simple_explanation', 'Category interpretation unavailable.')}",
        f"Saved test cohort accuracy: {_value(full_metrics.get('accuracy')) if evaluation.get('available') else 'Unavailable'}; disease-specific precision/recall/F1: {precision}/{recall}/{f1}.",
        f"Main image findings: segmentation {'available experimentally' if seg.get('ok') else 'unavailable'}; brightness {_value(quality.get('mean_brightness_0_255'), 'of 255')}; diameter {_value(abcde.get('D_maximum_diameter_pixels'), 'pixels')}.",
        f"Alternative model categories: {alternatives}.",
        f"Patient-reported information: {'; '.join(patient_items[:4])}.",
        f"Model agreement: {agreement}; calibrated scores: {result.get('calibration_status', 'Unavailable')}.",
        *(["Graph observation: " + str(next((item for graph in (exam.get('graph_explanations') or {}).values() for item in graph.get('actual_results', [])), "No graph observation available."))]),
        f"Information still required: {len(missing_information_items(history))} unreported fields or unrecorded examination items.",
        "General professional assessment: changing, bleeding, crusting, non-healing, painful, ulcerated, or concerning spots should be assessed by a qualified professional.",
        "This is a research output from one image and cannot confirm or exclude a condition.",
    ]
    return [
      {"number":"01","title":"Examination Information","items":[
        f"Examination ID: {exam.get('examination_id','Unavailable')}", f"Recorded model timestamp: {timestamp}",
        f"Image filename: {exam.get('filename','Unavailable')}", f"Image resolution: {meta.get('width','Unavailable')} × {meta.get('height','Unavailable')} pixels",
        f"Selected model: {result.get('model_name','Unavailable')} · version {result.get('model_version','Unavailable')}",
        f"Inference time: {_value(result.get('elapsed_seconds'),'seconds')} · full scan: {_value(result.get('total_analysis_seconds'),'seconds')}", *ham_lines]},
      {"number":"02","title":"Primary AI Classification","items":[
        ("Unable to classify this image reliably." if result.get("uncertain") else f"Highest-scoring category: {name} ({str(code).upper() if code else 'Unavailable'})."),
        f"Tentative model output: {name} ({str(code).upper() if code else 'Unavailable'}) · {category_score}.",
        f"General category: {knowledge.get('category','Unavailable')}.",
        f"Rejection status: {'rejected by existing uncertainty rule' if result.get('uncertain') else 'not rejected by existing uncertainty rule'}.",
        "Clinical confirmation: not provided; this software does not diagnose."]},
      {"number":"03","title":"Meaning of the Result","items":[knowledge.get("simple_explanation","Educational description unavailable."),
        explain_metric("model_score"), "A model score is not this image's accuracy or a personal disease probability."]},
      {"number":"04","title":"Patient-Reported History","items":[*patient_items,
        "History is user-reported, not independently verified, and is not an input to the image classifier."]},
      {"number":"05","title":"Image Quality Examination","items":[
        f"Resolution: {meta.get('width','Unavailable')} × {meta.get('height','Unavailable')} pixels.",
        f"Mean brightness: {_value(quality.get('mean_brightness_0_255'),'of 255')}; contrast SD: {_value(quality.get('contrast_std_0_255'))}.",
        f"Laplacian variance blur indicator: {_value(quality.get('laplacian_variance_blur_indicator'))}; overexposed pixels: {_value(quality.get('overexposed_pixel_percent'),'%')}; underexposed pixels: {_value(quality.get('underexposed_pixel_percent'),'%')}.",
        f"Heuristic flags: {', '.join(quality.get('technical_flags',[])) or 'none triggered'}.",
        "These technical heuristics do not verify image domain or clinical suitability."]},
      {"number":"06","title":"Lesion Appearance and Morphology","items":[
        f"Segmentation: {'experimental mask available' if seg.get('ok') else 'unavailable — '+str(seg.get('reason','not available'))}.",
        f"Shape descriptors: circularity {_value(descriptor.get('circularity'))}; compactness {_value(descriptor.get('compactness_perimeter_squared_over_area'))}; solidity {_value(descriptor.get('solidity'))}; eccentricity {_value(descriptor.get('eccentricity'))}.",
        f"Pixel measurements: area {_value(descriptor.get('segmented_area_pixels'),'pixels²')}; perimeter {_value(descriptor.get('perimeter_pixels'),'pixels')}; max span {_value(abcde.get('D_maximum_diameter_pixels'),'pixels')}.",
        "All are experimental pixel-space descriptors, not verified lesion boundaries or physical measurements. Image scale is unavailable."]},
      {"number":"07","title":"ABCDE Examination","items":[
        f"Asymmetry: horizontal {_value(abcde.get('A_asymmetry_horizontal_0_1'))}; vertical {_value(abcde.get('A_asymmetry_vertical_0_1'))}.",
        f"Border: {_value(abcde.get('B_border_irregularity'),'experimental contour irregularity')}.",
        f"Color: {_value(abcde.get('C_rgb_within_mask_std'),'within-mask RGB standard deviation')}.",
        f"Diameter: {_value(abcde.get('D_maximum_diameter_pixels'),'pixels')}; no physical calibration.",
        f"Evolution: {history.get('size_changes') or history.get('shape_changes') or history.get('color_changes') or 'Not reported'}; one image cannot measure evolution.",
        "These descriptors are not an ABCDE cancer-risk score."]},
      {"number":"08","title":"Color and Texture Findings","items":[
        f"Color region: {feat.get('region_scope','Unavailable')}.", f"RGB mean: {_value(feat.get('rgb_mean'))}; RGB standard deviation: {_value(feat.get('rgb_std'))}.",
        f"Color entropy: {_value(feat.get('color_entropy'))}; grayscale texture entropy: {_value(feat.get('shannon_entropy_gray'))}.",
        f"GLCM descriptors: {feat.get('texture','Unavailable')}.",
        "These are mathematical pixel summaries, not clinical colors, dermoscopic signs, or histology."]},
      {"number":"09","title":"AI Evidence and Alternative Classifications","items":[
        f"Top classification: {name} at {category_score}.", f"Alternatives: {alternatives}.",
        f"Top-two score margin: {_value(margin)}; predictive entropy: {_value(entropy,'nats')}.",
        f"Model agreement: {agreement}.",
        f"Supported explanation: {'heatmap from '+str((exam.get('explanation') or {}).get('model'))+'; indicates model sensitivity only' if exam.get('explanation') else 'unavailable'}.",
        "An attention map does not identify cancer tissue or prove medical relevance."]},
      {"number":"10","title":"Accuracy and Disease-Specific Performance","items":[
        (f"Held-out test accuracy: {_value(full_metrics.get('accuracy'))}; {explain_metric('accuracy')}" if evaluation.get('available') else "Overall test accuracy unavailable — "+evaluation.get('reason','')),
        (f"{name} precision: {precision}; recall: {recall}; F1: {f1}." if evaluation.get('available') and code else "Disease-specific metrics unavailable."),
        (f"Macro F1: {_value(full_metrics.get('macro_f1'))}; {explain_metric('macro_f1')}" if evaluation.get('available') else "Macro F1 unavailable."),
        (f"Balanced accuracy: {_value(full_metrics.get('balanced_accuracy'))}; {explain_metric('balanced_accuracy')}" if evaluation.get('available') else "Balanced accuracy unavailable."),
        f"These saved results describe {evaluation.get('n','an unavailable number of')} held-out dataset images, not this image's correctness."]},
      {"number":"11","title":"Information Still Required","items":missing_items},
      {"number":"12","title":"General Disease Information","items":[
        f"Definition: {knowledge.get('definition','Unavailable')}", f"General causes/origin: {knowledge.get('origin','Unavailable')}",
        f"Characteristics: {'; '.join(knowledge.get('characteristics',[])) or 'Unavailable'}",
        f"Symptoms: {'; '.join(knowledge.get('symptoms',[])) or 'Unavailable'}",
        f"Risk factors: {'; '.join(knowledge.get('risk_factors',[])) or 'Unavailable'}",
        f"Similar-appearing conditions: {'; '.join(knowledge.get('lookalikes',[])) or 'Unavailable'}",
        f"General diagnostic methods: {knowledge.get('assessment','Unavailable')}",
        f"General treatment information: {knowledge.get('general_treatment','Unavailable')}",
        "This is category-level education and is not an image finding or personalized treatment recommendation."]},
      {"number":"13","title":"Model Uncertainty and Limitations","items":[
        f"Top score: {_value(result.get('probability'))}; top-two margin: {_value(margin)}; entropy: {_value(entropy,'nats')}.",
        f"Calibration: {result.get('calibration_status','Unavailable')}; model agreement: {agreement}.",
        f"Existing rejection conditions: top score < {confidence_threshold:.2f}, margin < {margin_threshold:.2f}, or normalized entropy > {entropy_fraction:.2f}; observed reasons: {', '.join((result.get('uncertainty_details') or {}).get('reasons',[])) or 'none'}.",
        f"Existing rejection status: {'triggered' if result.get('uncertain') else 'not triggered'}; thresholds and model scores were not changed.",
        "HAM10000 cohort performance may not generalize beyond the dermoscopic dataset or acquisition conditions.",
        "A benign model label cannot rule out skin cancer; ordinary smartphone images may be outside the model's validated domain."]},
      {"number":"14","title":"General Professional Assessment Guidance","items":[
        knowledge.get("professional_assessment","A qualified professional can assess a concerning lesion."),
        "A clinician may use direct examination, dermoscopy, and histopathology when indicated; this application cannot replace those methods.",
        "Changing, bleeding, painful, crusting, ulcerated, non-healing, or concerning spots warrant assessment by a qualified professional.",
        "No medicine, dosage, personalized treatment, stage, prognosis, or urgency score is generated."]},
      {"number":"15","title":"Final AI Research Conclusion","items":conclusion},
    ]
