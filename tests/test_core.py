from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from src.config import CLASS_CODES, CLASS_NAMES
from src.data_split import leakage_safe_split
from src.duplicate_detection import difference_hash, hamming_distance, sha256_file
from src.preprocessing import load_rgb, image_quality
from src.database import add_prediction, list_predictions, delete_prediction, clear_history
from src.dataset_loader import safe_extract
from src.dataset_audit import audit_dataset
import zipfile
import pytest


def test_class_mapping_has_seven_consistent_classes():
    assert len(CLASS_CODES) == 7
    assert set(CLASS_CODES) == set(CLASS_NAMES)


def test_split_keeps_image_and_lesion_groups_together(tmp_path):
    rows=[]
    for c in CLASS_CODES:
        for lesion in range(12):
            for view in range(2):
                duplicate = c in {"akiec", "bcc"} and lesion == 0 and view == 0
                rows.append({"image_id":f"{c}_{lesion}_{view}","lesion_id":f"{c}_lesion_{lesion}","dx":c,
                             "sha256":"cross_class_exact_duplicate" if duplicate else f"{c}_{lesion}_{view}",
                             "phash_group":"cross_class_near_duplicate" if duplicate else f"single_{c}_{lesion}_{view}"})
    parts=leakage_safe_split(pd.DataFrame(rows),tmp_path)
    ids=[set(p.image_id) for p in parts.values()]
    lesions=[set(p.lesion_id) for p in parts.values()]
    hashes=[set(p.sha256) for p in parts.values()]
    near_groups=[set(p.phash_group) for p in parts.values()]
    assert all(not (ids[i]&ids[j]) for i,j in ((0,1),(0,2),(1,2)))
    assert all(not (lesions[i]&lesions[j]) for i,j in ((0,1),(0,2),(1,2)))
    assert all(not (hashes[i]&hashes[j]) for i,j in ((0,1),(0,2),(1,2)))
    assert all(not (near_groups[i]&near_groups[j]) for i,j in ((0,1),(0,2),(1,2)))


def test_image_helpers_and_hashes(tmp_path):
    image=np.zeros((40,60,3),dtype=np.uint8); image[:,30:]=180
    path=tmp_path/"sample.jpg"; Image.fromarray(image).save(path)
    loaded=load_rgb(path,32)
    assert loaded.shape==(32,32,3)
    assert len(sha256_file(path))==64
    assert hamming_distance(difference_hash(path),difference_hash(path))==0
    assert "brightness" in image_quality(loaded)


def test_sqlite_history_lifecycle(tmp_path):
    db=tmp_path/"history.sqlite3"
    row=add_prediction("test","mel",.7,False,.1,db)
    assert len(list_predictions(db))==1
    delete_prediction(row,db); assert list_predictions(db)==[]
    add_prediction("test","nv",.8,False,.1,db); clear_history(db)
    assert list_predictions(db)==[]


def test_safe_extract_collapses_duplicate_case_variant_archive_members(tmp_path):
    archive=tmp_path/"fixture.zip"; target=tmp_path/"out"
    with zipfile.ZipFile(archive,"w") as z:
        z.writestr("HAM10000_images_part_1/ISIC_001.jpg",b"same bytes")
        z.writestr("ham10000_images_part_1/ISIC_001.jpg",b"same bytes")
        z.writestr("HAM10000_metadata.csv","image_id,lesion_id,dx\nISIC_001,l1,nv\n")
        z.writestr("hmnist_8_8_RGB.csv","ignored")
    assert safe_extract(archive,target)==2
    assert len(list(target.rglob("*.jpg")))==1
    assert not list(target.rglob("hmnist*"))


def test_dataset_audit_reports_and_excludes_label_conflicts(tmp_path):
    data=tmp_path/"HAM10000"; part=data/"HAM10000_images_part_1"; part.mkdir(parents=True)
    Image.new("RGB",(32,32),(70,90,110)).save(part/"id1.jpg")
    Image.new("RGB",(32,32),(100,50,20)).save(part/"id2.jpg")
    pd.DataFrame([{"image_id":"id1","lesion_id":"l1","dx":"nv","age":30,"sex":"male"},
                  {"image_id":"id1","lesion_id":"l1","dx":"mel","age":30,"sex":"male"},
                  {"image_id":"id2","lesion_id":"l2","dx":"nv","age":None,"sex":None}]).to_csv(data/"HAM10000_metadata.csv",index=False)
    report=audit_dataset(data,tmp_path/"results")
    assert report["conflicting_label_image_ids"]==1
    manifest=pd.read_csv(tmp_path/"results"/"clean_dataset_manifest.csv")
    assert manifest.loc[manifest.image_id=="id1","metadata_conflict"].all()


def test_probability_normalization_and_pdf_report(tmp_path):
    pytest.importorskip("skimage")
    pytest.importorskip("reportlab")
    from sklearn.dummy import DummyClassifier
    import joblib
    from src.inference import predict_image
    from src.report import create_pdf
    image=np.zeros((64,64,3),dtype=np.uint8); image[16:48,16:48]=[120,45,80]
    image_path=tmp_path/"upload.png"; Image.fromarray(image).save(image_path)
    classifier=DummyClassifier(strategy="uniform",random_state=42).fit(np.zeros((7,2)),CLASS_CODES)
    model_path=tmp_path/"model.joblib"; joblib.dump({"model":classifier,"name":"test-model"},model_path)
    prediction=predict_image(image_path,model_path)
    assert len(prediction["probabilities"])==7
    assert abs(sum(prediction["probabilities"].values())-1)<1e-8
    report=create_pdf(prediction,tmp_path/"report.pdf")
    assert report.exists() and report.stat().st_size>100


def test_keras_seven_class_output_and_gradcam():
    tf=pytest.importorskip("tensorflow")
    from src.dl_models import build_model
    from src.gradcam import gradcam
    from src.gradcam_plus import gradcam_plus
    model=build_model("cnn",input_size=32,num_classes=7)
    assert model.output_shape==(None,7)
    heatmap=gradcam(model,np.zeros((32,32,3),dtype=np.uint8),class_index=0)
    assert heatmap.ndim==2 and np.isfinite(heatmap).all()
    plus=gradcam_plus(model,np.zeros((32,32,3),dtype=np.uint8),class_index=0)
    assert plus.ndim==2 and np.isfinite(plus).all()


def test_efficientnet_builder_emits_seven_softmax_outputs(tmp_path):
    pytest.importorskip("tensorflow")
    import tensorflow as tf
    from src.dl_models import build_model,get_backbone
    model=build_model("efficientnetb0",input_size=32,num_classes=7,weights=None)
    assert model.output_shape==(None,7)
    assert model.layers[-1].activation.__name__=="softmax"
    assert get_backbone(model).output_shape[-1]==1280
    artifact=tmp_path/"efficientnet.keras"; model.save(artifact)
    loaded=tf.keras.models.load_model(artifact,compile=False)
    assert loaded.output_shape==(None,7) and get_backbone(loaded).output_shape[-1]==1280


def test_validation_temperature_scaling_and_uncertainty():
    from src.calibration import fit_temperature,apply_temperature
    from src.uncertainty import summarize_uncertainty
    probs=np.full((14,7),.02); probs[np.arange(14),np.tile(np.arange(7),2)]=.88
    labels=np.tile(np.asarray(CLASS_CODES),2)
    temperature=fit_temperature(probs,labels,CLASS_CODES)
    calibrated=apply_temperature(probs,temperature)
    assert temperature>0 and np.allclose(calibrated.sum(axis=1),1)
    details=summarize_uncertainty(np.full(7,1/7))
    assert details["uncertain"] and "high predictive entropy" in details["reasons"]
