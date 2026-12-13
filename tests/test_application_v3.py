from datetime import datetime, timedelta, timezone
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src import case_management as cases
from src.image_analysis import color_texture_features, decode_image, dermoscopy_transform, segment_lesion
from src.localization import LANGUAGES, label
from src.research_report_v3 import build_case_report

def _sample_png():
    image=Image.new("RGB",(256,256),(230,220,205)); ImageDraw.Draw(image).ellipse((52,66,203,190),fill=(45,30,42))
    output=BytesIO(); image.save(output,format="PNG"); return output.getvalue()


def test_case_store_requires_consent_and_migrates_separate_local_schema(tmp_path):
    db=tmp_path/"research.sqlite3"
    with pytest.raises(PermissionError):
        cases.save_examination("R-TEST","L-TEST","Back",{}, {},"abc",consent=False,path=db)
    exam=cases.save_examination("R-TEST","L-TEST","Back",{"reported_symptoms":["Itching"]},
        {"predicted_code":"nv","probabilities":{"nv":1}},"hash",consent=True,path=db)
    case=cases.get_case("R-TEST",db)
    assert case["examinations"][0]["examination_id"]==exam
    assert case["history"]["reported_symptoms"]==["Itching"]
    assert case["lesions"][0]["location"]=="Back"


def test_case_exports_reviews_and_delete_cascade(tmp_path):
    db=tmp_path/"research.sqlite3"
    exam=cases.save_examination("R-1","L-1","Head and face",{},
        {"predicted_code":"mel"},"hash",consent=True,path=db)
    review=cases.add_review(exam,"reviewer","Independent note","mel","Agree","No external record","Draft",path=db)
    assert cases.export_case("R-1",db)["reviews"][0]["review_id"]==review
    assert cases.delete_case("R-1",db)==[]
    assert cases.get_case("R-1",db) is None


def test_case_retention_is_manual_and_query_is_parameterized(tmp_path):
    db=tmp_path/"research.sqlite3"
    for cid in ("R-a","R-b"):
        cases.save_examination(cid,"L-"+cid[-1],"Other",{}, {"predicted_code":"nv"},"hash",consent=True,path=db)
    with cases.connect(db) as conn:
        old=(datetime.now(timezone.utc)-timedelta(days=100)).isoformat()
        conn.execute("UPDATE cases SET updated_at=? WHERE case_id=?",(old,"R-a"))
    assert cases.cases_older_than(90,db)==["R-a"]
    assert cases.list_cases("%",db)


def test_advanced_image_features_and_segmentation_methods_are_bounded():
    rgb,_=decode_image(_sample_png())
    display=dermoscopy_transform(rgb,brightness=10,contrast=1.2,gamma=1.1,clahe=True,sharpen=.3)
    assert display.shape==rgb.shape
    gray=dermoscopy_transform(rgb,view="Grayscale")
    assert gray.shape==rgb.shape[:2]
    feature=color_texture_features(rgb)
    assert set(feature["texture"]) >= {"glcm_contrast","glcm_correlation","glcm_homogeneity","glcm_energy","glcm_dissimilarity"}
    assert len(feature["dominant_palette"])<=4
    for method in ("Otsu","Adaptive","GrabCut","K-means color","Watershed"):
        result=segment_lesion(rgb,method,use_grabcut=method=="GrabCut",iterations=1)
        assert "ok" in result
        if result["ok"]:
            assert result["descriptors"]["segmented_area_pixels"]>0
            assert "major_axis_length_pixels" in result["descriptors"]


def test_v3_report_builds_and_language_labels_are_available():
    p={c:1/7 for c in ("akiec","bcc","bkl","df","mel","nv","vasc")}
    result={"predicted_code":"nv","predicted_name":"Melanocytic nevi","probability":p["nv"],
        "probabilities":p,"top_three":[{"code":"nv","name":"Melanocytic nevi","probability":p["nv"]}],
        "uncertain":True,"uncertainty_details":{"max_probability":p["nv"],"top_two_margin":0.01,"entropy":1.9}}
    pdf=build_case_report("R-TEST","L-TEST","Back",{"age_range":"Prefer not to answer"},result,
        quality={"technical_status":"review"},language="English")
    assert pdf.startswith(b"%PDF") and len(pdf)>1500
    assert LANGUAGES==("English","Hindi","Bengali")
    assert label("Hindi","summary")!="Examination summary"

