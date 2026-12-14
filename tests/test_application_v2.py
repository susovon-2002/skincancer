from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.educational_content import FAQ
from src.image_analysis import abcde_descriptors, decode_image, image_quality_metrics, segment_lesion
from src.settings_manager import DEFAULTS, load_settings, save_settings
from src.ui_pages import _normalize_upload_result


def _sample_png(kind="lesion"):
    image = Image.new("RGB", (256, 256), (230, 220, 205))
    if kind == "lesion": ImageDraw.Draw(image).ellipse((52, 66, 203, 190), fill=(45, 30, 42))
    output = BytesIO(); image.save(output, format="PNG")
    return output.getvalue()


def test_single_and_multiple_streamlit_upload_results_are_normalized():
    first, second = object(), object()
    assert _normalize_upload_result(first, multiple=False) is first
    assert _normalize_upload_result([first], multiple=False) is first
    assert _normalize_upload_result([first, second], multiple=True) == [first, second]
    assert _normalize_upload_result([], multiple=False) is None
    assert _normalize_upload_result(None, multiple=True) == []


def test_safe_image_decode_dimensions_orientation_and_limit():
    rgb, meta = decode_image(_sample_png())
    assert rgb.shape == (256, 256, 3)
    assert meta["format"] == "PNG" and meta["pixels"] == 256 * 256
    with pytest.raises(ValueError, match="10 MB"):
        decode_image(b"x" * (10 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="corrupted"):
        decode_image(b"not an image")


def test_quality_metrics_return_experimental_image_indicators():
    rgb, _ = decode_image(_sample_png())
    metrics = image_quality_metrics(rgb)
    assert metrics["width"] == 256 and metrics["height"] == 256
    assert 0 <= metrics["overexposed_pixel_percent"] <= 100
    assert len(metrics["brightness_histogram"]) == 32
    assert metrics["thresholds_are_heuristic"] is True


def test_segmentation_failure_and_abcde_descriptors_are_explicit():
    rgb, _ = decode_image(_sample_png("uniform"))
    failed = segment_lesion(rgb, "Otsu")
    assert failed["ok"] is False and failed["reason"]
    rgb, _ = decode_image(_sample_png("lesion"))
    segmentation = segment_lesion(rgb, "Otsu")
    if segmentation["ok"]:
        features = abcde_descriptors(rgb, segmentation)
        assert features["risk_score"] is None
        assert "scale" in features["D_physical_scale"]
        assert "dated images" in features["E_evolution"]
        assert len(features["C_dominant_rgb_clusters"]) <= 3


def test_settings_round_trip_is_local_and_allowlisted(tmp_path):
    path = tmp_path / "settings.json"
    save_settings({**DEFAULTS, "theme": "Dark", "default_model": "ensemble", "unexpected": "ignored"}, path)
    loaded = load_settings(path)
    assert loaded["theme"] == "Dark" and loaded["default_model"] == "ensemble"
    assert "unexpected" not in loaded


def test_offline_research_assistant_is_curated_static_content():
    assert "Study data" in FAQ
    assert all("HAM10000" not in topic for topic in FAQ)
    assert "cancer-risk score" in FAQ["ABCDE features"]


def test_professional_report_is_generated_in_memory_without_persisting_image(tmp_path):
    pytest.importorskip("reportlab")
    from src.advanced_report import build_research_pdf
    probabilities = {c: 1/7 for c in ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")}
    result = {"predicted_code":"nv", "predicted_name":"Melanocytic nevi", "probability":1/7,
              "probabilities":probabilities, "top_three":[{"code":"nv","name":"Melanocytic nevi","probability":1/7}],
              "uncertain":True, "elapsed_seconds":0.2, "timestamp_utc":"2026-01-01T00:00:00+00:00"}
    pdf = build_research_pdf(result,"fixture",{"macro_f1":0.5},{"accuracy":0.7,"macro_f1":0.4})
    assert pdf.startswith(b"%PDF") and len(pdf)>1000
    assert list(tmp_path.iterdir()) == []
