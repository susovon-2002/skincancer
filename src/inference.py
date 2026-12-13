"""Small, explicit inference helpers; model artifacts are loaded only on demand."""
from __future__ import annotations
from pathlib import Path
import time
import json
from functools import lru_cache
import numpy as np
from .config import CLASS_CODES, CLASS_NAMES, MODELS
from .preprocessing import load_rgb, image_quality
from .uncertainty import summarize_uncertainty
from .calibration import apply_temperature


@lru_cache(maxsize=1)
def _load_deep_encoder(path: str,modified_ns: int):
    try: import tensorflow as tf
    except ImportError as exc: raise RuntimeError("TensorFlow is required for the EfficientNet embedding model") from exc
    encoder_path=Path(path)
    if not encoder_path.exists(): raise FileNotFoundError("The production EfficientNetB0 encoder is missing")
    from .dl_models import load_model as load_dl_model
    model=load_dl_model(tf,encoder_path,compile=False)
    from .dl_models import get_backbone
    backbone=get_backbone(model)
    return tf.keras.Model(model.inputs,backbone(model.inputs,training=False),
                          name=f"{backbone.name}_inference_encoder")


def _deep_embedding(image_path: Path) -> np.ndarray:
    encoder_path=Path(__file__).resolve().parents[1]/"models"/"dl"/"efficientnetb0.keras"
    if not encoder_path.exists(): raise FileNotFoundError("The production EfficientNetB0 encoder is missing")
    encoder=_load_deep_encoder(str(encoder_path),encoder_path.stat().st_mtime_ns)
    image=load_rgb(image_path,224).astype(np.float32)
    return encoder.predict(image[None,...],verbose=0)[0].reshape(1,-1)


def predict_image(image_path: Path, model_path: Path, model_name: str | None = None) -> dict:
    started = time.perf_counter()
    if model_path.suffix.lower() == ".json":
        bundle=json.loads(model_path.read_text(encoding="utf-8"))
        if bundle.get("kind") not in {"ml_probability_ensemble","probability_ensemble"}: raise ValueError("Unknown JSON model artifact")
        probs=np.zeros(len(CLASS_CODES),dtype=float)
        for member in bundle["members"]:
            member_path=(MODELS/member["path"]).resolve()
            prediction=predict_image(image_path,member_path,model_name=member["name"])
            member_probs=prediction["probabilities"]
            for i,label in enumerate(CLASS_CODES): probs[i]+=float(member["weight"])*member_probs[label]
        image=load_rgb(image_path)
        model_name=model_name or "validation_selected_ensemble"
        model=None
    elif model_path.suffix.lower() in {".keras", ".h5"}:
        try: import tensorflow as tf
        except ImportError as exc: raise RuntimeError("TensorFlow is required to load this model") from exc
        from .dl_models import load_model as load_dl_model
        model = load_dl_model(tf,model_path,compile=False)
        image = load_rgb(image_path, int(model.input_shape[1]))
        probs = model.predict(np.expand_dims(image.astype(np.float32), 0), verbose=0)[0]
    else:
        import joblib
        from .feature_extraction import extract_features
        obj = joblib.load(model_path)
        model = obj.get("model") if isinstance(obj, dict) else obj
        image = load_rgb(image_path)
        feature_source=obj.get("feature_source","") if isinstance(obj,dict) else ""
        x = _deep_embedding(image_path) if "EfficientNetB0" in feature_source else extract_features(image_path).reshape(1, -1)
        probs = model.predict_proba(x)[0]
        model_name = model_name or (obj.get("name") if isinstance(obj, dict) else None)
    if len(probs) != len(CLASS_CODES): raise ValueError("Model output does not match the seven-class mapping")
    classes = getattr(model, "classes_", None) if model is not None else None
    if classes is not None:
        ordered = np.zeros(7, dtype=float)
        for label, probability in zip(classes, probs): ordered[CLASS_CODES.index(label)] = probability
        probs = ordered
    calibration_path=model_path.with_name(f"{model_path.stem}.temperature.json")
    if calibration_path.exists():
        temperature=json.loads(calibration_path.read_text(encoding="utf-8"))["temperature"]
        probs=apply_temperature(probs,temperature)
    top = np.argsort(probs)[::-1][:3]
    confidence = float(probs[top[0]])
    uncertainty=summarize_uncertainty(probs)
    return {"predicted_code": CLASS_CODES[int(top[0])], "predicted_name": CLASS_NAMES[CLASS_CODES[int(top[0])]],
            "probability": confidence, "top_three": [{"code": CLASS_CODES[int(i)], "name": CLASS_NAMES[CLASS_CODES[int(i)]], "probability": float(probs[i])} for i in top],
            "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASS_CODES)},
            "uncertain": uncertainty["uncertain"], "uncertainty_details": uncertainty,
            "quality": image_quality(image), "model": model_name or model_path.stem,
            "model_version": model_path.stat().st_mtime_ns, "elapsed_seconds": time.perf_counter() - started}
