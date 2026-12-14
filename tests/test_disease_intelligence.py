from __future__ import annotations

import zipfile

from src.accuracy_explainer import METRIC_EXPLANATIONS, explain_metric
from src.config import CLASS_CODES, CLASS_NAMES
from src.disease_knowledge import all_disease_knowledge, get_disease_knowledge
from src.disease_reasoning import summarize_result, validate_reasoning
from src.disease_report import build_reports
from src.disease_visualization import build_figures, class_error_analysis, load_evaluation
from src.graph_interpretation import interpret_figure
from src.ham_metadata import match_ham10000_metadata
from src.config import DATA_ROOT
from src.research_interpretation import build_report_sections
from src.structured_findings import validate_findings


def test_knowledge_base_has_all_seven_complete_entries_and_real_references():
    knowledge = all_disease_knowledge()
    assert set(knowledge) == set(CLASS_CODES)
    required = {
        "name", "abbreviation", "full_medical_name", "category", "definition", "simple_explanation", "origin",
        "characteristics", "symptoms", "risk_factors", "common_locations",
        "lookalikes", "assessment", "general_treatment", "prevention",
        "professional_assessment", "limitations", "references", "dataset_grouping",
    }
    for code in CLASS_CODES:
        entry = knowledge[code]
        assert entry["name"] == CLASS_NAMES[code]
        assert entry["abbreviation"] == code.upper()
        assert entry["full_medical_name"] == CLASS_NAMES[code]
        assert required <= set(entry)
        assert entry["references"]
        assert all(ref["url"].startswith("https://") and ref["checked_on"] for ref in entry["references"])
    assert "combined" in knowledge["akiec"]["dataset_grouping"].lower()
    assert "groups multiple" in knowledge["bkl"]["dataset_grouping"].lower()
    assert "broad" in knowledge["vasc"]["dataset_grouping"].lower()
    try:
        get_disease_knowledge("unknown")
    except KeyError:
        pass
    else:
        raise AssertionError("Unknown classes must be rejected")


def test_plain_language_metric_definitions_cover_all_requested_metrics():
    for key in ("model_score", "accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "entropy", "margin", "uncertainty"):
        assert explain_metric(key) and key in METRIC_EXPLANATIONS


def test_saved_test_metrics_and_confusion_analysis_match_predictions():
    evaluation = load_evaluation()
    assert evaluation["available"], evaluation["reason"]
    assert evaluation["n"] == 1431
    assert evaluation["stored_confusion_matches_predictions"] is True
    assert abs(evaluation["accuracy"] - evaluation["stored_metrics"]["accuracy"]) < 1e-12
    bcc = class_error_analysis(evaluation, "bcc")
    assert (bcc["tp"], bcc["fp"], bcc["fn"], bcc["tn"]) == (44, 51, 30, 1306)
    assert abs(bcc["precision"] - evaluation["classification_report"]["bcc"]["precision"]) < 1e-12
    assert abs(bcc["recall"] - evaluation["classification_report"]["bcc"]["recall"]) < 1e-12


def test_disease_performance_graphs_use_full_labels_and_saved_predictions():
    evaluation = load_evaluation()
    scores = {code: (1.0 if code == "bcc" else 0.0) for code in CLASS_CODES}
    figures = build_figures(evaluation, scores, "bcc")
    assert {"per_class_metrics", "confusion", "normalized_confusion", "roc", "precision_recall", "calibration", "current_uncertainty", "disease_confusion"} <= set(figures)
    assert "dataset_distribution" not in figures
    simple_figures=build_figures(evaluation,scores,"bcc",include_secondary=False)
    assert set(simple_figures)=={"current_scores","top_three","current_uncertainty"}
    labels = list(figures["per_class_metrics"].data[0].y)
    assert set(labels) == set(CLASS_NAMES.values())
    assert "Basal cell carcinoma" in list(figures["disease_confusion"].data[0].y)
    explanation=interpret_figure(figures["confusion"],data_source="saved test labels")
    assert explanation["data_source"]=="saved test labels"
    assert "True category" in explanation["axis_labels"]["y"]
    assert explanation["actual_results"]
    assert "true=" in explanation["actual_results"][0] and "predicted=" in explanation["actual_results"][0]


def test_missing_saved_evaluation_is_explicitly_unavailable(tmp_path):
    evaluation = load_evaluation(tmp_path)
    assert evaluation["available"] is False
    assert evaluation["reason"]
    assert "reason" in build_figures(evaluation)


def test_ham_metadata_requires_exact_filename_and_file_hash():
    import pandas as pd
    manifest=pd.read_csv(DATA_ROOT.parent.parent/"results"/"clean_dataset_manifest.csv")
    row=manifest.iloc[0]
    image_path=__import__("pathlib").Path(row["image_path"])
    image_bytes=image_path.read_bytes()
    match=match_ham10000_metadata(image_bytes,image_path.name)
    assert match and match["image_id"]==image_path.stem
    assert match["lesion_id"] and match["age"] is not None and match["sex"] and match["localization"]
    assert match["dx"] and match["ground_truth_is_prediction_input"] is False
    assert match_ham10000_metadata(image_bytes,"different_filename.jpg") is None


def _sample_exam(evaluation):
    row = evaluation["frame"].iloc[0]
    probs = {code: float(row[f"p_{code}"]) for code in CLASS_CODES}
    ranked = sorted(CLASS_CODES, key=lambda code: probs[code], reverse=True)
    code = ranked[0]
    top = [{"code": c, "name": CLASS_NAMES[c], "probability": probs[c]} for c in ranked[:3]]
    return {
        "examination_id": "DS-TEST-0001", "filename": "heldout.jpg", "metadata": {"width": 600, "height": 450, "format": "JPEG"},
        "patient_history": {"location": "Not reported"},
        "quality": {"width": 600, "height": 450, "mean_brightness_0_255": 100.0, "contrast_std_0_255": 35.0,
                    "laplacian_variance_blur_indicator": 50.0, "overexposed_pixel_percent": 0.0,
                    "underexposed_pixel_percent": 0.0, "technical_flags": []},
        "segmentation": {"ok": True, "descriptors": {"circularity": 0.5, "segmented_area_pixels": 1000.0, "perimeter_pixels": 100.0,
                                                           "contour_irregularity": 1.1}},
        "abcde": {"ok": True, "A_asymmetry_horizontal_0_1": .1, "A_asymmetry_vertical_0_1": .2,
                  "B_border_irregularity": 1.1, "C_rgb_within_mask_std": [2, 3, 4], "D_maximum_diameter_pixels": 50.0},
        "color_texture": {"rgb_mean": [100, 110, 120], "rgb_std": [2, 3, 4], "region_scope": "experimental segmentation mask",
                          "texture": {"glcm_contrast": .3}},
        "explanation": {"model": "cnn", "target": code}, "comparison": None,
        "result": {"predicted_code": code, "predicted_name": CLASS_NAMES[code], "probability": probs[code],
                   "probabilities": probs, "top_three": top, "model_name": "ensemble", "model_version": "test",
                   "timestamp_utc": "2026-12-12T00:00:00+00:00", "elapsed_seconds": 1.2,
                   "total_analysis_seconds": 3.4, "uncertain": True, "uncertainty_details": {
                       "max_probability": probs[code], "top_two_margin": probs[ranked[0]]-probs[ranked[1]],
                       "entropy": 1.2, "reasons": ["small top-class margin"]}, "calibration_status": "Calibrated model scores"},
    }


def test_structured_sections_and_findings_are_traceable_and_reportable():
    evaluation = load_evaluation()
    exam = _sample_exam(evaluation)
    exam["report_evaluation"] = {k: evaluation.get(k) for k in ("model", "split", "n", "accuracy", "macro_f1", "balanced_accuracy", "macro_roc_auc_ovr")}
    reasoning = summarize_result(exam, evaluation)
    assert validate_reasoning(reasoning) == []
    sections = build_report_sections(exam, evaluation, get_disease_knowledge(reasoning["primary_code"]), class_error_analysis(evaluation, reasoning["primary_code"]))
    assert len(sections) == 15
    assert [s["number"] for s in sections] == [f"{i:02d}" for i in range(1, 16)]
    assert all(section["items"] for section in sections)
    assert validate_findings(reasoning["findings"]) == []
    assert "Unable to classify" in " ".join(sections[1]["items"])
    assert "Not reported" in " ".join(sections[10]["items"])
    assert "graph" not in " ".join(sections[10]["items"]).lower()
    assert "No patient-reported history" in " ".join(sections[3]["items"])
    assert len(sections)==15


def test_pdf_and_docx_generation_produces_real_documents(tmp_path):
    evaluation = load_evaluation()
    exam = _sample_exam(evaluation)
    exam["report_evaluation"] = {k: evaluation.get(k) for k in ("model", "split", "n", "accuracy", "macro_f1", "balanced_accuracy", "macro_roc_auc_ovr")}
    reasoning = summarize_result(exam, evaluation)
    knowledge = get_disease_knowledge(reasoning["primary_code"])
    sections = build_report_sections(exam, evaluation, knowledge, class_error_analysis(evaluation, reasoning["primary_code"]))
    figures=build_figures(evaluation)
    graph_notes={"confusion":interpret_figure(figures["confusion"],data_source="saved held-out test predictions")}
    pdf, docx = build_reports(exam=exam, evaluation=evaluation, knowledge=knowledge, sections=sections, findings=reasoning["findings"],graph_explanations=graph_notes)
    assert pdf.startswith(b"%PDF")
    assert docx.startswith(b"PK")
    path=tmp_path/"report.docx"; path.write_bytes(docx)
    with zipfile.ZipFile(path) as archive:
        xml=archive.read("word/document.xml").decode("utf-8")
    assert "SECTION 15" in xml
    assert "AI-generated research examination report" in xml
    assert "Data source: saved held-out test predictions" in xml
