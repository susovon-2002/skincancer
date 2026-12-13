"""Native Streamlit V2 pages that reuse stored predictions and model artifacts."""
from __future__ import annotations

from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import gc
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.config import CLASS_CODES, CLASS_NAMES, MODELS, RESULTS, ROOT
from src.database import add_prediction, clear_history, delete_prediction, list_predictions
from src.educational_content import FAQ
from src.image_analysis import abcde_descriptors, decode_image, image_quality_metrics, segment_lesion
from src.inference import predict_image
from src.settings_manager import load_settings, save_settings

TEST_METRICS = RESULTS / "metrics" / "test_metrics.json"
REGISTRY_PATH = MODELS / "registry" / "model_registry.json"
AUDIT_PATH = RESULTS / "dataset_audit.json"


def _json(path: Path, default=None):
    if not path.exists(): return default
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError): return default


def registry() -> dict:
    return _json(REGISTRY_PATH, {}) or {}


def selected_model() -> dict:
    return registry().get("selected_model") or {}


def model_options(include_ensemble=True) -> dict[str, Path]:
    reg = registry(); found = {}
    for name, item in reg.get("candidates", {}).items():
        if not include_ensemble and item.get("kind") == "ensemble": continue
        path = (MODELS / item["path"]).resolve()
        if path.exists(): found[name] = path
    return found


def _ensure_session():
    if "v2_settings" not in st.session_state: st.session_state.v2_settings = load_settings()
    if "v2_inference_cache" not in st.session_state: st.session_state.v2_inference_cache = {}
    if "v2_analysis_cache" not in st.session_state: st.session_state.v2_analysis_cache = {}
    if "v2_result_key" not in st.session_state: st.session_state.v2_result_key = None


def _settings():
    _ensure_session()
    return st.session_state.v2_settings


def _result_cache_key(data: bytes, model_name: str) -> str:
    return sha256(data).hexdigest() + ":" + model_name


def _infer_bytes(data: bytes, filename: str, model_name: str) -> dict:
    """Session-only result cache: image bytes are not persisted or globally cached."""
    options = model_options()
    chosen = selected_model().get("name") if model_name == "Automatic best available" else model_name
    if not chosen or chosen not in options: raise FileNotFoundError("The requested production model is unavailable in the registry.")
    key = _result_cache_key(data, chosen)
    _ensure_session()
    cached = st.session_state.v2_inference_cache.get(key)
    if cached is not None:
        st.session_state.v2_result_key = key
        return cached
    rgb, metadata = decode_image(data)
    suffix = Path(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}: suffix = ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        temp.write(data); temp_path = Path(temp.name)
    try:
        result = predict_image(temp_path, options[chosen], model_name=chosen)
    finally:
        temp_path.unlink(missing_ok=True)
    result["upload_metadata"] = metadata
    result["image_sha256"] = sha256(data).hexdigest()
    result["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result["model_name"] = chosen
    result["calibration_status"] = "Calibrated model scores" if registry().get("candidates", {}).get(chosen, {}).get("calibration") else "Uncalibrated model scores"
    st.session_state.v2_inference_cache[key] = result
    st.session_state.v2_result_key = key
    return result


def _quality_cached(data: bytes, image_key: str) -> tuple[np.ndarray, dict]:
    key = image_key + ":quality"
    _ensure_session()
    if key not in st.session_state.v2_analysis_cache:
        rgb, meta = decode_image(data)
        st.session_state.v2_analysis_cache[key] = (image_quality_metrics(rgb), meta)
    rgb, meta = decode_image(data)
    return rgb, {**meta, **st.session_state.v2_analysis_cache[key][0]}


def _normalize_upload_result(files, multiple: bool):
    """Normalize Streamlit's single and multi-file return shapes."""
    if multiple:
        return list(files or [])
    if not files:
        return None
    if isinstance(files, (list, tuple)):
        return files[0] if files else None
    return files


def _upload_picker(label="Upload dermoscopic image(s)", key="image_upload", multiple=False):
    raw_files = st.file_uploader(label, type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=multiple, key=key)
    files = _normalize_upload_result(raw_files, multiple)
    uploads = files if multiple else ([files] if files is not None else [])
    if uploads:
        for uploaded in uploads:
            data = uploaded.getvalue()
            try:
                _, meta = decode_image(data)
                st.caption(f"{uploaded.name} · {meta['width']} × {meta['height']} px · {meta['format']} · {len(data)/1024:.1f} KB · orientation {meta['orientation']}")
            except ValueError as exc:
                st.error(f"{uploaded.name}: {exc}")
        st.info("HAM10000 contains dermoscopic images. Ordinary photographs may be outside the model's validated domain; the app does not treat unsupported images as healthy skin.")
    return files


def _show_probabilities(result: dict, key: str):
    probs = result.get("probabilities", {})
    values = [float(probs.get(code, 0)) for code in CLASS_CODES]
    if len(values) != 7 or not np.isfinite(values).all() or not np.isclose(sum(values), 1, atol=1e-5):
        st.error("The model did not return a valid seven-class probability vector.")
        return
    rows = pd.DataFrame({"Class": [f"{code.upper()} · {CLASS_NAMES[code]}" for code in CLASS_CODES],
                         "Abbreviation": list(CLASS_CODES), "Model score": values})
    rows = rows.sort_values("Model score", ascending=True)
    fig = px.bar(rows, x="Model score", y="Class", orientation="h", range_x=[0, 1],
                 color="Model score", color_continuous_scale=["#B9D8DE", "#087E8B", "#12304A"],
                 hover_data={"Abbreviation": True, "Model score": ":.3%"})
    fig.update_layout(height=370, coloraxis_showscale=False, margin=dict(l=8,r=8,t=16,b=10))
    st.plotly_chart(fig, use_container_width=True, key=key)
    top = result.get("top_three", [])
    cols = st.columns(3)
    for i, item in enumerate(top):
        cols[i].metric(f"#{i+1} {item.get('code','').upper()}", item.get("name", "Unavailable"), f"{item.get('probability',0):.1%} model score")
    sorted_probs = sorted(values, reverse=True)
    margin = sorted_probs[0] - sorted_probs[1]
    entropy = float(-(np.clip(values, 1e-12, 1) * np.log(np.clip(values, 1e-12, 1))).sum())
    st.caption(f"Top-one/top-two margin: {margin:.3f} · predictive entropy: {entropy:.3f} nats · {result.get('calibration_status','Model scores')}. These scores are not an individual clinical risk estimate.")
    st.dataframe(rows.sort_values("Model score", ascending=False).style.format({"Model score": "{:.3%}"}), hide_index=True, use_container_width=True)


def _analysis_for(data: bytes, key: str, method="Otsu", grabcut=False):
    cache_key = f"{key}:seg:{method}:{grabcut}"
    _ensure_session()
    if cache_key not in st.session_state.v2_analysis_cache:
        rgb, _ = decode_image(data)
        st.session_state.v2_analysis_cache[cache_key] = segment_lesion(rgb, method, grabcut)
    return st.session_state.v2_analysis_cache[cache_key]


def _agreement_for(data: bytes, filename: str, model_names: list[str], image_key: str):
    options = model_options()
    cachekey = image_key + ":agreement:" + ",".join(model_names)
    _ensure_session()
    if cachekey in st.session_state.v2_analysis_cache: return st.session_state.v2_analysis_cache[cachekey]
    rows = []
    bar = st.progress(0, text="Running existing models sequentially…")
    for i, name in enumerate(model_names):
        if name not in options: continue
        result = _infer_bytes(data, filename, name)
        ensemble_bundle=_json(MODELS/"ensemble"/"ensemble.json",{}) or {}
        rows.append({"model": name, "predicted_code": result["predicted_code"],
                     "predicted_name": result["predicted_name"], "score": result["probability"],
                     "seconds": result["elapsed_seconds"], "probabilities": result["probabilities"],
                     "weight": next((x.get("weight") for x in ensemble_bundle.get("members", []) if x.get("name") == name), None),
                     "validation_macro_f1": registry().get("candidates", {}).get(name, {}).get("metrics", {}).get("macro_f1"),
                     "validation_balanced_accuracy": registry().get("candidates", {}).get(name, {}).get("metrics", {}).get("balanced_accuracy")})
        bar.progress((i + 1) / max(1, len(model_names)), text=f"Finished {name}")
        gc.collect()
    bar.empty()
    if rows:
        chosen = selected_model().get("name")
        ensemble_label = next((r["predicted_code"] for r in rows if r["model"] == chosen), None)
        counts = pd.Series([r["predicted_code"] for r in rows]).value_counts()
        for row in rows: row["agrees_with_ensemble"] = (row["predicted_code"] == ensemble_label) if ensemble_label else None
        n_agree = sum(r["agrees_with_ensemble"] is True for r in rows) if ensemble_label else None
        payload = {"rows": rows, "agreement_count": n_agree, "model_count": len(rows),
                   "predicted_label_counts": counts.to_dict(), "ensemble_label": ensemble_label}
    else: payload = {"rows": [], "agreement_count": None, "model_count": 0}
    st.session_state.v2_analysis_cache[cachekey] = payload
    return payload


def _header(title: str, subtitle: str):
    st.title(title); st.caption(subtitle)


def home_dashboard():
    _header("DermaScan AI V3.0 Pro", "Explainable Dermatology Research and Intelligent Skin Lesion Analysis Platform")
    st.warning("Research use only. Model output is not a diagnosis, patient-specific cancer risk, or substitute for professional assessment.")
    audit = _json(AUDIT_PATH, {}) or {}; test = _json(TEST_METRICS, {}) or {}; reg = registry()
    metrics = test if test else {}
    options = model_options()
    history = list_predictions()
    avg_time = float(np.mean([r[6] for r in history])) if history else None
    columns = st.columns(6)
    columns[0].metric("Audited images", f"{audit.get('valid_image_files', 0):,}" if audit else "Unavailable")
    columns[1].metric("Supported categories", len(CLASS_CODES))
    columns[2].metric("Production models", len(options))
    columns[3].metric("Selected model", reg.get("selected_model",{}).get("name", "Unavailable"))
    columns[4].metric("Test accuracy", f"{metrics['accuracy']:.1%}" if "accuracy" in metrics else "Unavailable")
    columns[5].metric("Test macro F1", f"{metrics['macro_f1']:.3f}" if "macro_f1" in metrics else "Unavailable")
    second = st.columns(4)
    second[0].metric("Test balanced accuracy", f"{metrics['balanced_accuracy']:.3f}" if "balanced_accuracy" in metrics else "Unavailable")
    second[1].metric("Completed local predictions", len(history))
    second[2].metric("Mean saved inference time", f"{avg_time:.2f} s" if avg_time is not None else "No saved predictions")
    second[3].metric("Dataset near-duplicate pairs", audit.get("near_duplicate_pairs", "Unavailable"))
    st.subheader("Dataset distribution")
    dist_path = RESULTS / "class_distribution.csv"
    if dist_path.exists():
        dist = pd.read_csv(dist_path)
        if {"dx", "count"}.issubset(dist.columns):
            fig = px.bar(dist, x="dx", y="count", color="dx", color_discrete_sequence=["#087E8B", "#12304A", "#31A6A6", "#6AA4B8", "#E39B54", "#53768C", "#97B8C8"],
                         labels={"dx":"HAM10000 class", "count":"Images"})
            fig.update_layout(showlegend=False, margin=dict(l=8,r=8,t=20,b=8)); st.plotly_chart(fig, use_container_width=True)
    else: st.info("Stored class distribution is not available.")
    st.subheader("Workflow")
    flow=st.columns(5)
    for col,label in zip(flow,["1 · Upload","2 · Validate","3 · Saved models","4 · Explain / compare","5 · Export report"]):
        col.markdown(f"<div style='padding:14px;border:1px solid #DCE6EC;border-radius:12px;background:#fff;text-align:center;font-weight:650'>{label}</div>",unsafe_allow_html=True)
    recent = history[:5]
    if recent:
        st.subheader("Recent prediction history")
        st.dataframe(pd.DataFrame(recent, columns=["ID","UTC timestamp","Model","Predicted class","Model score","Uncertain","Seconds"]), hide_index=True, use_container_width=True)
    if _settings().get("developer_diagnostics"):
        with st.expander("Developer diagnostics", expanded=False):
            st.json({"dataset_audit":audit,"selected_model":reg.get("selected_model"),
                     "test_metric_source":str(TEST_METRICS.relative_to(ROOT)),"registry_candidates":list(reg.get("candidates",{}))})


def ai_image_prediction():
    _header("AI Image Prediction", "Run the registry-selected production model on a locally validated image.")
    st.info("The model was evaluated on dermoscopic images. Ordinary photographs may be outside its validated domain; the app never interprets an unsupported image as healthy.")
    uploads = _upload_picker("Upload one or more JPG, JPEG, PNG, or WebP images", "prediction_uploads", multiple=True)
    camera = st.camera_input("Optional camera capture", key="prediction_camera")
    if camera: uploads = (uploads or []) + [camera]
    if not uploads:
        st.markdown("Choose a supported image to begin. Your image is analyzed locally and is not saved by default.")
        return
    valid = []
    for f in uploads:
        try:
            data = f.getvalue(); rgb, meta = decode_image(data); valid.append((f, data, rgb, meta))
        except ValueError as exc: st.error(f"{f.name}: {exc}")
    if not valid: return
    selected_file = st.selectbox("Image to analyze", [f.name for f, *_ in valid], key="prediction_selected_file")
    uploaded, data, rgb, metadata = next(item for item in valid if item[0].name == selected_file)
    options = model_options()
    if not options:
        st.error("No production model is available in the registry."); return
    choices = ["Automatic best available"] + sorted(options)
    default_model = _settings().get("default_model", "Automatic best available")
    default_index = choices.index(default_model) if default_model in choices else 0
    model_name = st.selectbox("Production model", choices, index=default_index, key="prediction_model")
    filehash = sha256(data).hexdigest()
    current_key = _result_cache_key(data, selected_model().get("name") if model_name == "Automatic best available" else model_name)
    if st.session_state.get("v2_result_key") and st.session_state.v2_result_key != current_key:
        st.session_state.v2_result_key = None
    c1,c2,c3 = st.columns([2,1,1]); c1.image(rgb, caption=uploaded.name, use_container_width=True)
    c2.write("**Validated file**"); c2.write(f"{metadata['width']} × {metadata['height']} px"); c2.write(f"{metadata['format']} · {len(data)/1024:.1f} KB")
    c2.write(f"Aspect ratio {metadata['aspect_ratio']:.3f}"); c2.write(f"EXIF orientation {metadata['orientation']}")
    save_history = c3.checkbox("Save prediction metadata to local history", value=bool(_settings().get("save_history",False)), key="save_prediction_history")
    if st.button("Analyze image", type="primary", key="run_prediction"):
        try:
            with st.spinner("Loading the selected saved model and analyzing the image…"):
                result = _infer_bytes(data, uploaded.name, model_name)
                st.session_state.v2_result_key = current_key
                st.session_state.v2_last_result = result
                st.session_state.v2_last_bytes = data
                if save_history and not result.get("history_saved"):
                    rowid=add_prediction(result["model_name"],result["predicted_code"],result["probability"],result["uncertain"],result["elapsed_seconds"])
                    result["history_saved"]=True; result["history_id"]=rowid
            st.success("Analysis complete. Model output is a research result, not a diagnosis.")
        except Exception as exc: st.error(f"Image analysis could not be completed: {exc}")
    result = st.session_state.get("v2_last_result")
    if not result or result.get("image_sha256") != filehash or result.get("model_name") != (selected_model().get("name") if model_name == "Automatic best available" else model_name):
        return
    _render_prediction_report(result, data, rgb, uploaded.name)


def _render_prediction_report(result: dict, data: bytes, rgb: np.ndarray, filename: str):
    st.divider(); st.subheader(f"Prediction: {result['predicted_name']} ({result['predicted_code'].upper()})")
    details = result.get("uncertainty_details", {})
    if result.get("uncertain"): st.warning("Uncertainty heuristic requests review: " + ", ".join(details.get("reasons", [])))
    else: st.info("No configured uncertainty heuristic was triggered; this does not establish diagnostic certainty.")
    tabs = st.tabs(["Prediction overview","Class probabilities","Model agreement","Image quality","Lesion features","Explainable AI","Research interpretation","Download report"])
    with tabs[0]:
        col1,col2=st.columns([1,1.2]); col1.image(rgb, caption=filename, use_container_width=True)
        col2.metric("Top class model score", f"{result['probability']:.1%}")
        col2.write(f"**Selected model:** {result.get('model_name',result.get('model'))}")
        col2.write(f"**Model version:** {result.get('model_version','Unavailable')}")
        col2.write(f"**Prediction time (UTC):** {result.get('timestamp_utc','Unavailable')}")
        col2.write(f"**Inference time:** {result.get('elapsed_seconds',0):.2f} s")
        col2.write(f"**Image quality indicator:** {result.get('quality',{}).get('status','Unavailable')}")
        col2.caption(result.get("calibration_status", "Model scores"))
        st.caption("A model score is not an individual's probability of cancer. Image-level evaluation does not guarantee patient-level independence.")
    with tabs[1]: _show_probabilities(result,"result_probabilities")
    with tabs[2]:
        names=list(model_options())
        if len(names)<2: st.info("Only one registry model is available; agreement cannot be calculated.")
        else:
            selected_name=selected_model().get("name")
            defaults=([selected_name] if selected_name in names else [])+[n for n in names if n!=selected_name][:2]
            chosen=st.multiselect("Existing models to compare", names, default=defaults, key="result_agreement_models")
            if st.button("Run sequential model comparison", key="result_agreement_run"):
                payload=_agreement_for(data,filename,chosen,result["image_sha256"])
                payload["image_key"]=result["image_sha256"]
                st.session_state.v2_last_agreement=payload
            payload=st.session_state.get("v2_last_agreement")
            if payload and payload.get("image_key") != result["image_sha256"]: payload=None
            if payload:
                st.metric("Models matching selected ensemble class", f"{payload.get('agreement_count','—')} / {payload.get('model_count',0)}")
                rows=payload["rows"]
                st.dataframe(pd.DataFrame([{k:r[k] for k in ("model","predicted_code","predicted_name","score","seconds","agrees_with_ensemble","weight","validation_macro_f1","validation_balanced_accuracy")} for r in rows]), hide_index=True, use_container_width=True)
                if rows:
                    probs=pd.DataFrame([{"model":r["model"],**r["probabilities"]} for r in rows]).melt(id_vars="model",var_name="class",value_name="model score")
                    st.plotly_chart(px.bar(probs,x="class",y="model score",color="model",barmode="group",range_y=[0,1]),use_container_width=True)
                    weighted=[{"model":r["model"],"class":code,"weighted contribution":float(r["weight"])*float(r["probabilities"][code])}
                              for r in rows if isinstance(r.get("weight"),(int,float)) for code in CLASS_CODES]
                    if weighted:
                        st.plotly_chart(px.bar(pd.DataFrame(weighted),x="class",y="weighted contribution",color="model",barmode="stack",
                            title="Stored ensemble member contributions"),use_container_width=True)
                    pred=[r["predicted_code"] for r in rows]; matrix=pd.DataFrame([[int(a==b) for b in pred] for a in pred],index=[r["model"] for r in rows],columns=[r["model"] for r in rows])
                    st.plotly_chart(px.imshow(matrix,text_auto=True,color_continuous_scale="Teal",labels={"x":"Model","y":"Model","color":"Same class"}),use_container_width=True)
            else: st.caption("Comparison is opt-in and runs only the models you select, one at a time.")
    with tabs[3]:
        q=image_quality_metrics(rgb)
        cards=st.columns(4); cards[0].metric("Dimensions",f"{q['width']} × {q['height']}"); cards[1].metric("Brightness",f"{q['mean_brightness_0_255']:.1f}/255")
        cards[2].metric("Laplacian variance",f"{q['laplacian_variance_blur_indicator']:.1f}"); cards[3].metric("Image entropy",f"{q['grayscale_entropy_bits']:.2f} bits")
        st.write(f"Technical status: **{q['technical_status']}** · flags: {', '.join(q['technical_flags']) if q['technical_flags'] else 'none'}")
        st.plotly_chart(px.bar(pd.DataFrame({"RGB channel":["Red","Green","Blue"],"Mean":q["rgb_mean"],"Standard deviation":q["rgb_std"]}).melt(id_vars="RGB channel"),x="RGB channel",y="value",color="variable",barmode="group"),use_container_width=True)
        st.caption("Quality indicators and dark-thin-structure estimates are heuristic. They cannot establish dermoscopic validity or diagnosis.")
    with tabs[4]:
        method=st.selectbox("Classical segmentation method",["Otsu","Adaptive","GrabCut"],key="result_segment_method")
        if st.button("Calculate experimental descriptors",key="result_segment_run"):
            segmented=_analysis_for(data,result["image_sha256"],method if method!="GrabCut" else "Otsu",grabcut=method=="GrabCut")
            segmented["image_key"]=result["image_sha256"]
            st.session_state.v2_last_segmentation=segmented
        seg=st.session_state.get("v2_last_segmentation")
        if seg and seg.get("image_key") != result["image_sha256"]: seg=None
        if seg:
            if seg.get("ok"):
                ca,cb=st.columns(2); ca.image(seg["mask_full"],caption="Experimental binary mask"); cb.image(seg["overlay_full"],caption="Contour (teal) and hull (amber)")
                st.dataframe(pd.DataFrame([{"descriptor":k,"value":v} for k,v in seg["descriptors"].items() if not isinstance(v,list)]),hide_index=True,use_container_width=True)
                st.warning(seg["note"])
            else: st.info(seg.get("reason","No stable mask found."))
        else: st.caption("Run segmentation explicitly. Unstable masks are reported as unavailable; no clinical boundary is inferred.")
    with tabs[5]:
        deep = {name:path for name,path in model_options(include_ensemble=False).items() if path.suffix==".keras"}
        if not deep: st.info("No saved neural network is available for Grad-CAM.")
        else:
            explain_name=st.selectbox("Explanation source model",sorted(deep),index=sorted(deep).index("cnn") if "cnn" in deep else 0,key="explain_model")
            explain_class=st.selectbox("Class score to explain",[f"{c} · {CLASS_NAMES[c]}" for c in CLASS_CODES],key="explain_class")
            opacity=st.slider("Heatmap opacity",0.1,0.9,float(_settings().get("heatmap_opacity",0.45)),0.05,key="explain_opacity")
            cmap=st.selectbox("Colormap",["jet","turbo","magma","viridis"],index=0,key="explain_cmap")
            if st.button("Generate Grad-CAM and Grad-CAM++",key="explain_run"):
                try:
                    import tensorflow as tf
                    from src.dl_models import load_model as load_dl_model
                    from src.gradcam import gradcam
                    from src.gradcam_plus import gradcam_plus
                    model=load_dl_model(tf,deep[explain_name],compile=False)
                    if not any(isinstance(layer,tf.keras.layers.Conv2D) for layer in model.layers): raise ValueError("This architecture does not expose a supported convolutional explanation layer.")
                    code=explain_class.split(" · ")[0]; classidx=CLASS_CODES.index(code)
                    image=np.asarray(Image.fromarray(rgb).resize((int(model.input_shape[2]),int(model.input_shape[1]))),dtype=np.uint8).astype(np.float32)
                    hm=gradcam(model,image,class_index=classidx); hp=gradcam_plus(model,image,class_index=classidx)
                    def overlay(heat):
                        import cv2
                        color=getattr(cv2,"COLORMAP_"+cmap.upper(),cv2.COLORMAP_JET)
                        scaled=cv2.resize(heat,(rgb.shape[1],rgb.shape[0]))
                        colored=cv2.applyColorMap(np.uint8(np.clip(scaled,0,1)*255),color)[...,::-1]
                        return np.uint8(np.clip(rgb*(1-opacity)+colored*opacity,0,255))
                    st.session_state.v2_explanation={"model":explain_name,"code":code,"image_key":result["image_sha256"],"gradcam":hm,"gradcam_plus":hp,
                        "overlay":overlay(hm),"overlay_plus":overlay(hp),"rgb":rgb.copy()}
                except Exception as exc: st.info(f"Explanation unavailable for this model: {exc}")
            exp=st.session_state.get("v2_explanation")
            if exp and exp["model"]==explain_name and exp.get("image_key")==result["image_sha256"]:
                cols=st.columns(4)
                for c,key,title in zip(cols,["rgb","overlay","overlay_plus","gradcam"],["Preprocessed image","Grad-CAM overlay","Grad-CAM++ overlay","Grad-CAM heatmap"]): c.image(exp[key],caption=title,use_container_width=True)
                png=BytesIO(); Image.fromarray(exp["overlay"]).save(png,format="PNG")
                st.download_button("Download heatmap overlay",png.getvalue(),f"{exp['model']}_{exp['code']}_gradcam.png","image/png",key="download_heatmap")
                st.caption(f"Explanation source: saved {exp['model']} model · explained score: {CLASS_NAMES[exp['code']]}. Heatmaps are not lesion boundaries.")
    with tabs[6]:
        st.write(f"The model's leading dataset category is **{CLASS_NAMES[result['predicted_code']]}** ({result['predicted_code'].upper()}).")
        st.write("This output describes the model's pattern match to HAM10000 labels. It does not establish whether a lesion is benign or malignant in an individual.")
        st.write("Image score: **"+result.get("calibration_status","Model scores")+"**. A calibrated score is still not a patient-specific probability or clinical risk estimate.")
        st.write("HAM10000 contains repeated lesions and no verified patient identifiers. The stored lesion-level split cannot guarantee patient-independent evaluation.")
        st.info("Seek qualified medical assessment for a new, changing, bleeding, symptomatic, or concerning lesion. Do not use this app to delay care.")
    with tabs[7]:
        st.write("Create an AI research analysis report. The uploaded image is included only if you explicitly opt in below.")
        include=st.checkbox("Include this uploaded image in the downloaded PDF",value=False,key="report_include_image")
        include_heatmap=st.checkbox("Include the current explanation heatmap if available",value=False,key="report_include_heatmap")
        if st.button("Prepare downloadable research report",key="prepare_pdf"):
            try:
                from src.advanced_report import build_research_pdf
                validation=_json(RESULTS/"metrics"/"ensemble_selection.json",{}) or {}
                vm=validation.get("validation_metrics") if result.get("model_name")=="ensemble" else registry().get("candidates",{}).get(result.get("model_name"),{}).get("metrics")
                tm=_json(TEST_METRICS,{}) or {}
                heat=None; exp=st.session_state.get("v2_explanation")
                if include_heatmap and exp:
                    buffer=BytesIO(); Image.fromarray(exp["overlay"]).save(buffer,format="PNG"); heat=buffer.getvalue()
                pdf=build_research_pdf(result,result.get("model_name",result.get("model")),vm,tm,
                    image_bytes=data if include else None,quality=image_quality_metrics(rgb),
                    descriptors=st.session_state.get("v2_last_segmentation",{}).get("descriptors") if st.session_state.get("v2_last_segmentation",{}).get("image_key")==result["image_sha256"] else None,heatmap_png=heat)
                st.session_state.v2_pdf=pdf
            except Exception as exc: st.error(f"Report generation failed: {exc}")
        if st.session_state.get("v2_pdf"):
            st.download_button("Download PDF report",st.session_state.v2_pdf,"dermascan_research_analysis.pdf","application/pdf",key="download_pdf")
        row={"image_sha256":result["image_sha256"],"timestamp_utc":result["timestamp_utc"],"model":result.get("model_name"),
             "predicted_code":result["predicted_code"],"predicted_name":result["predicted_name"],"probability":result["probability"],
             "uncertain":result["uncertain"],"probabilities":result["probabilities"]}
        st.download_button("Download result JSON",json.dumps(row,indent=2),"dermascan_prediction.json","application/json",key="download_json")
        st.download_button("Download probabilities CSV",pd.DataFrame([{"class":k,"score":v} for k,v in result["probabilities"].items()]).to_csv(index=False),"class_probabilities.csv","text/csv",key="download_probs_csv")


def advanced_image_analysis():
    _header("Advanced Image Analysis", "Technical quality indicators and optional classical image segmentation.")
    files=_upload_picker("Choose a JPG, PNG, or WebP image", "advanced_image_upload")
    if not files: st.info("Upload an image to inspect its technical properties."); return
    data=files.getvalue()
    try: rgb,meta=decode_image(data)
    except ValueError as exc: st.error(str(exc)); return
    q=image_quality_metrics(rgb); a,b=st.columns([1,1]); a.image(rgb,caption=files.name,use_container_width=True)
    with b:
        st.subheader("Measured image properties")
        st.dataframe(pd.DataFrame([{"property":k.replace("_"," "),"value":v} for k,v in q.items() if isinstance(v,(int,float,str))]),hide_index=True,use_container_width=True)
        st.caption("Thresholds and dark-thin-structure estimates are experimental indicators, not diagnosis or validation of dermoscopic origin.")
    st.plotly_chart(px.bar(pd.DataFrame({"Bin":range(32),"Pixel count":q["brightness_histogram"]}),x="Bin",y="Pixel count",title="Grayscale brightness distribution"),use_container_width=True)
    method=st.selectbox("Segmentation preview",["Otsu","Adaptive","GrabCut"],key="advanced_seg_method")
    if st.button("Preview segmentation",key="advanced_seg_run"):
        seg=segment_lesion(rgb,method if method!="GrabCut" else "Otsu",use_grabcut=method=="GrabCut")
        st.session_state.advanced_seg=seg
    seg=st.session_state.get("advanced_seg")
    if seg:
        if seg.get("ok"):
            ca,cb=st.columns(2); ca.image(seg["mask_full"],caption="Mask"); cb.image(seg["overlay_full"],caption="Contour overlay")
            st.dataframe(pd.DataFrame([{"descriptor":k,"value":v} for k,v in seg["descriptors"].items()]),hide_index=True,use_container_width=True)
            st.warning(seg["note"])
        else: st.info(seg.get("reason","No usable mask."))


def abcde_analysis():
    _header("ABCDE Feature Analysis", "Experimental image descriptors for education; no clinical risk score is calculated.")
    st.warning("Pixel-based descriptors do not establish a lesion boundary or diagnosis. Physical diameter requires a valid scale; evolution requires multiple dated images of the same lesion.")
    uploads=_upload_picker("Upload one or more dated images of the same lesion", "abcde_images", multiple=True)
    if not uploads: return
    items=[]
    datecols=st.columns(min(3,len(uploads)))
    for i,upload in enumerate(uploads):
        try:
            data=upload.getvalue(); rgb,meta=decode_image(data)
            dt=datecols[i%len(datecols)].date_input(f"Date · {upload.name}",value=date.today(),key=f"abcde_date_{i}")
            items.append((upload,data,rgb,dt,meta))
        except ValueError as exc: st.error(f"{upload.name}: {exc}")
    method=st.selectbox("Segmentation preview",["Otsu","Adaptive"],key="abcde_segment_method")
    if st.button("Calculate ABCDE descriptors",key="abcde_run"):
        results=[]
        for upload,data,rgb,dt,meta in items:
            seg=segment_lesion(rgb,method)
            feature=abcde_descriptors(rgb,seg)
            results.append({"file":upload.name,"date":dt,"rgb":rgb,"seg":seg,"features":feature})
        st.session_state.abcde_results=results
    results=st.session_state.get("abcde_results",[])
    if not results: return
    for item in results:
        st.subheader(item["file"])
        if item["seg"].get("ok"):
            import cv2
            overlay=item["seg"]["overlay_full"].copy(); h,w=overlay.shape[:2]
            cv2.line(overlay,(w//2,0),(w//2,h-1),(255,0,220),1)
            cv2.line(overlay,(0,h//2),(w-1,h//2),(255,0,220),1)
            contours,_=cv2.findContours(item["seg"]["mask_full"],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                x,y,bw,bh=cv2.boundingRect(max(contours,key=cv2.contourArea))
                cv2.line(overlay,(x,y),(x+bw,y+bh),(255,210,0),2)
            st.image(overlay,caption="Experimental contour/hull, symmetry axes, and bounding-span guide",width=480)
            st.dataframe(pd.DataFrame([{"feature":k.replace("_"," "),"value":v} for k,v in item["features"].items()]),hide_index=True,use_container_width=True)
        else: st.info(item["features"].get("reason","Segmentation unavailable."))
    if len(results)>1:
        results.sort(key=lambda x:x["date"])
        st.subheader("Chronological comparison")
        cols=st.columns(len(results))
        for col,item in zip(cols,results): col.image(item["rgb"],caption=f"{item['date']} · {item['file']}",use_container_width=True)
        evolution=[]
        for item in results:
            features=item["features"]
            color=features.get("C_rgb_within_mask_std")
            evolution.append({"date":item["date"],"file":item["file"],
                "experimental diameter px":features.get("D_maximum_diameter_pixels"),
                "mean RGB dispersion":float(np.mean(color)) if color else None})
        st.dataframe(pd.DataFrame(evolution),hide_index=True,use_container_width=True)
        st.info("Visual differences can reflect camera angle, magnification, lighting, compression, and scale. They do not establish progression.")


def explainable_ai_studio():
    _header("Explainable AI Studio", "Generate Grad-CAM explanations from saved convolutional models.")
    st.info("Explanation heatmaps show image regions associated with one model class score. They are not confirmed lesion boundaries.")
    # Reuse the complete prediction page's explanation view to keep one inference pipeline.
    ai_image_prediction()


def model_agreement_analysis():
    _header("Model Agreement Analysis", "Compare real predictions from selected saved models, sequentially.")
    upload=_upload_picker("Choose one image", "agreement_image")
    if not upload: return
    data=upload.getvalue()
    try: rgb,_=decode_image(data)
    except ValueError as exc: st.error(str(exc)); return
    st.image(rgb,width=480)
    names=list(model_options())
    if len(names)<2: st.info("Only one production model is available; agreement cannot be calculated."); return
    selected_name=selected_model().get("name")
    defaults=([selected_name] if selected_name in names else [])+[n for n in names if n!=selected_name][:2]
    chosen=st.multiselect("Models to run sequentially",names,default=defaults,key="agreement_models")
    key=sha256(data).hexdigest()
    if st.button("Run selected models",type="primary",key="agreement_run"):
        st.session_state.page_agreement={**_agreement_for(data,upload.name,chosen,key),"image_key":key}
    result=st.session_state.get("page_agreement")
    if result and result.get("image_key")!=key: result=None
    if result and result.get("rows"):
        st.metric("Models agreeing with ensemble class",f"{result['agreement_count']} / {result['model_count']}" if result["agreement_count"] is not None else "Ensemble unavailable")
        df=pd.DataFrame([{k:r[k] for k in ("model","predicted_code","predicted_name","score","seconds","agrees_with_ensemble","weight","validation_macro_f1","validation_balanced_accuracy")} for r in result["rows"]])
        st.dataframe(df,hide_index=True,use_container_width=True)
        probs=pd.DataFrame([{"model":r["model"],**r["probabilities"]} for r in result["rows"]]).melt(id_vars="model",var_name="class",value_name="score")
        st.plotly_chart(px.bar(probs,x="class",y="score",color="model",barmode="group",range_y=[0,1]),use_container_width=True)
        predicted=[r["predicted_code"] for r in result["rows"]]
        matrix=pd.DataFrame([[int(a==b) for b in predicted] for a in predicted],index=[r["model"] for r in result["rows"]],columns=[r["model"] for r in result["rows"]])
        st.plotly_chart(px.imshow(matrix,text_auto=True,labels={"x":"Model","y":"Model","color":"Same class"}),use_container_width=True)


def image_comparison():
    _header("Image Comparison", "Compare image properties and model outputs; image changes do not establish disease progression.")
    files=_upload_picker("Upload two or more images", "comparison_images",multiple=True)
    if not files or len(files)<2: st.info("Choose at least two images to compare."); return
    selected_names=st.multiselect("Images to include",[f.name for f in files],default=[f.name for f in files[:min(4,len(files))]],key="comparison_selection")
    model=st.selectbox("Saved model for image scoring",["Automatic best available"]+sorted(model_options()),key="comparison_model")
    if st.button("Compare images",key="comparison_run"):
        out=[]; progress=st.progress(0,text="Comparing images…")
        for i,file in enumerate([f for f in files if f.name in selected_names]):
            data=file.getvalue()
            try:
                rgb,meta=decode_image(data); q=image_quality_metrics(rgb); pred=_infer_bytes(data,file.name,model)
                out.append({"file":file.name,"rgb":rgb,"quality":q,"prediction":pred,"meta":meta})
            except Exception as exc: st.error(f"{file.name}: {exc}")
            progress.progress((i+1)/max(len(selected_names),1))
        progress.empty(); st.session_state.comparison_results=out
    results=st.session_state.get("comparison_results",[])
    if results:
        cols=st.columns(len(results))
        for col,item in zip(cols,results):
            col.image(item["rgb"],caption=item["file"],use_container_width=True)
            col.write(f"{item['meta']['width']}×{item['meta']['height']} px · {item['quality']['technical_status']}")
            col.write(f"Prediction: {item['prediction']['predicted_name']} · {item['prediction']['probability']:.1%}")
        p=pd.DataFrame([{"file":x["file"],**x["prediction"]["probabilities"]} for x in results])
        st.plotly_chart(px.bar(p.melt(id_vars="file",var_name="class",value_name="score"),x="class",y="score",color="file",barmode="group",range_y=[0,1]),use_container_width=True)
        metrics=pd.DataFrame([{"file":x["file"],"width":x["meta"]["width"],"height":x["meta"]["height"],"brightness":x["quality"]["mean_brightness_0_255"],"contrast":x["quality"]["contrast_std_0_255"],"laplacian variance":x["quality"]["laplacian_variance_blur_indicator"],"grayscale entropy":x["quality"]["grayscale_entropy_bits"]} for x in results])
        st.dataframe(metrics,hide_index=True,use_container_width=True)


def batch_classification():
    _header("Batch Classification", "Run sequential inference, review failures, and export model outputs.")
    uploads=_upload_picker("Select multiple images", "batch_images",multiple=True)
    if not uploads: return
    options=model_options()
    if not options: st.error("No registered production model is available."); return
    name=st.selectbox("Saved model",["Automatic best available"]+sorted(options),key="batch_model")
    if st.button("Classify batch",type="primary",key="batch_run"):
        rows=[]; errors=[]; bar=st.progress(0,text="Starting sequential batch inference…")
        for i,u in enumerate(uploads):
            try:
                data=u.getvalue(); _,meta=decode_image(data); pred=_infer_bytes(data,u.name,name)
                rows.append({"file":u.name,"width":meta["width"],"height":meta["height"],"predicted_code":pred["predicted_code"],
                    "predicted_name":pred["predicted_name"],"model_score":pred["probability"],"uncertain":pred["uncertain"],
                    "quality_status":pred.get("quality",{}).get("status"),"inference_seconds":pred["elapsed_seconds"],**{f"p_{k}":v for k,v in pred["probabilities"].items()}})
            except Exception as exc: errors.append({"file":u.name,"error":str(exc)})
            bar.progress((i+1)/len(uploads),text=f"Processed {i+1} of {len(uploads)}")
        bar.empty(); st.session_state.batch_rows=rows; st.session_state.batch_errors=errors
    rows=st.session_state.get("batch_rows")
    if rows is not None:
        df=pd.DataFrame(rows); st.metric("Completed",len(df)); st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button("Export CSV",df.to_csv(index=False),"dermascan_batch.csv","text/csv")
        try:
            import openpyxl  # noqa: F401
            buffer=BytesIO()
            with pd.ExcelWriter(buffer,engine="openpyxl") as writer: df.to_excel(writer,index=False,sheet_name="Predictions")
            st.download_button("Export Excel",buffer.getvalue(),"dermascan_batch.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except ImportError: st.caption("Excel export is unavailable because openpyxl is not installed; CSV export remains available.")
        errors=st.session_state.get("batch_errors",[])
        if errors: st.warning("Some images could not be processed."); st.dataframe(pd.DataFrame(errors),hide_index=True)


def dataset_analytics():
    _header("Dataset Analytics", "Read-only views of existing HAM10000 metadata, audit, and split artifacts.")
    audit=_json(AUDIT_PATH,{}) or {}; cols=st.columns(5)
    cols[0].metric("Valid images",f"{audit.get('valid_image_files',0):,}" if audit else "Unavailable")
    cols[1].metric("Metadata rows",f"{audit.get('metadata_rows',0):,}" if audit else "Unavailable")
    cols[2].metric("Invalid files",audit.get("invalid_image_files","Unavailable"))
    cols[3].metric("Missing images",audit.get("missing_images","Unavailable"))
    cols[4].metric("Near-duplicate pairs",audit.get("near_duplicate_pairs","Unavailable"))
    split_path=ROOT/"dataset"/"splits"
    splits=[]
    for name in ("train","validation","test"):
        path=split_path/f"{name}.csv"
        if path.exists():
            df=pd.read_csv(path,usecols=["dx"]); counts=df.dx.value_counts().reindex(CLASS_CODES,fill_value=0)
            splits.append({"partition":name,"images":len(df),"distinct_classes":int((counts>0).sum()),**{c:int(counts[c]) for c in CLASS_CODES}})
    if splits:
        st.subheader("Existing split counts")
        splitdf=pd.DataFrame(splits); st.dataframe(splitdf,hide_index=True,use_container_width=True)
        long=splitdf.melt(id_vars=["partition","images","distinct_classes"],value_vars=list(CLASS_CODES),var_name="class",value_name="images per class")
        st.plotly_chart(px.bar(long,x="class",y="images per class",color="partition",barmode="group"),use_container_width=True)
    else: st.info("Existing split summaries are unavailable.")
    dist_path=RESULTS/"class_distribution.csv"
    if dist_path.exists():
        dist=pd.read_csv(dist_path)
        if {"dx","count"}.issubset(dist.columns):
            st.subheader("Dataset class imbalance")
            fig=px.bar(dist,x="dx",y="count",color="count",color_continuous_scale="Teal",labels={"dx":"Class","count":"Images"})
            st.plotly_chart(fig,use_container_width=True)
            if len(dist): st.caption(f"Largest to smallest class count ratio: {dist['count'].max()/max(dist['count'].min(),1):.1f}:1")
    manifest_path=RESULTS/"clean_dataset_manifest.csv"
    if manifest_path.exists():
        st.subheader("Metadata distributions")
        manifest=pd.read_csv(manifest_path)
        cols=[c for c in ("age","sex","localization","dx_type") if c in manifest]
        selected=st.selectbox("Metadata field",cols,key="dataset_field") if cols else None
        if selected:
            counts=manifest[selected].fillna("Missing").astype(str).value_counts().rename_axis(selected).reset_index(name="count")
            st.plotly_chart(px.bar(counts,x=selected,y="count",color=selected),use_container_width=True)
            st.dataframe(counts,hide_index=True,use_container_width=True)
        with st.expander("Search dataset metadata"):
            query=st.text_input("Filter rows by text",key="dataset_search")
            view=manifest
            if query:
                mask=manifest.astype(str).apply(lambda col:col.str.contains(query,case=False,na=False)).any(axis=1); view=manifest[mask]
            st.dataframe(view.head(500),hide_index=True,use_container_width=True)
            st.caption(f"Showing up to 500 of {len(view):,} matching rows.")
    with st.expander("Audit details"):
        st.json(audit)
    st.caption("This page reads saved artifacts only. It does not rewrite the dataset, partitions, or audit outputs.")


def model_performance():
    _header("Model Performance", "Explore existing validation comparisons and the untouched held-out test evaluation.")
    reg=registry(); candidates=reg.get("candidates",{})
    leaderboard_path=RESULTS/"metrics"/"validation_leaderboard.csv"
    if leaderboard_path.exists():
        df=pd.read_csv(leaderboard_path)
        st.subheader("Validation leaderboard")
        st.caption("Validation metrics were used for model selection. They are not test metrics.")
        keep=[c for c in ("name","kind","macro_f1","balanced_accuracy","melanoma_sensitivity","accuracy") if c in df]
        st.dataframe(df[keep].sort_values("macro_f1",ascending=False),hide_index=True,use_container_width=True)
        if "macro_f1" in df and "name" in df:
            st.plotly_chart(px.bar(df.sort_values("macro_f1",ascending=True),x="macro_f1",y="name",orientation="h",color="kind",labels={"macro_f1":"Validation macro F1","name":"Model"}),use_container_width=True)
    else: st.info("No validation leaderboard has been saved.")
    selected=reg.get("selected_model",{}); test=_json(TEST_METRICS,{}) or {}
    if test:
        st.subheader("Selected model · held-out test")
        st.caption(f"Selected on validation only. Test set size: {test.get('n','Unavailable'):,} images.")
        metrics=[("Accuracy",test.get("accuracy")),("Macro F1",test.get("macro_f1")),("Balanced accuracy",test.get("balanced_accuracy")),
                 ("Melanoma sensitivity",test.get("melanoma_sensitivity")),("Macro ROC-AUC OVR",test.get("macro_roc_auc_ovr")),
                 ("Weighted F1",test.get("classification_report",{}).get("weighted avg",{}).get("f1-score"))]
        cols=st.columns(3)
        for i,(name,value) in enumerate(metrics): cols[i%3].metric(name,f"{value:.3f}" if isinstance(value,(float,int)) else "Unavailable")
        st.warning("The test results are from the saved held-out evaluation. Patient independence cannot be guaranteed because HAM10000 has no verified patient identifiers.")
        tabs=st.tabs(["Confusion matrix","Per-class report","ROC and calibration","Training history","Model details"])
        with tabs[0]:
            cm=pd.DataFrame(test.get("confusion_matrix",[]),index=CLASS_CODES,columns=CLASS_CODES)
            if not cm.empty: st.plotly_chart(px.imshow(cm,text_auto=True,color_continuous_scale="Teal",labels={"x":"Predicted","y":"True","color":"Images"}),use_container_width=True)
        with tabs[1]:
            report=test.get("classification_report",{})
            rows=[{"class":code,**report.get(code,{})} for code in CLASS_CODES]
            cm=np.asarray(test.get("confusion_matrix",[]),dtype=float)
            if cm.shape==(7,7):
                total=cm.sum(); fp=cm.sum(axis=0)-np.diag(cm); fn=cm.sum(axis=1)-np.diag(cm); tp=np.diag(cm); tn=total-tp-fp-fn
                for i,row in enumerate(rows): row["specificity"] = float(tn[i]/max(tn[i]+fp[i],1))
            # PR-AUC is computed only from the saved held-out predictions, without model inference.
            prediction_path=RESULTS/"predictions"/"test_predictions.csv"
            if prediction_path.exists():
                saved=pd.read_csv(prediction_path)
                if {"true_label",*[f"p_{c}" for c in CLASS_CODES]}.issubset(saved.columns):
                    from sklearn.metrics import average_precision_score
                    y=pd.Categorical(saved.true_label,categories=CLASS_CODES).codes
                    onehot=np.eye(7)[y]
                    for i,row in enumerate(rows): row["pr_auc"] = float(average_precision_score(onehot[:,i],saved[f"p_{CLASS_CODES[i]}"]))
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
            recalls=test.get("per_class_recall",{})
            if recalls: st.plotly_chart(px.bar(pd.DataFrame({"class":list(recalls),"recall":list(recalls.values())}),x="class",y="recall",range_y=[0,1]),use_container_width=True)
        with tabs[2]:
            for name in ("roc_curves_test.png","precision_recall_test.png","calibration_test.png"):
                path=RESULTS/"charts"/name
                if path.exists(): st.image(str(path),caption=name.replace("_"," ").replace(".png",""),use_container_width=True)
            st.write({"ROC-AUC OVR":test.get("macro_roc_auc_ovr"),"Brier score":test.get("multiclass_brier_score"),
                      "top-label ECE":test.get("top_label_expected_calibration_error_10_bins"),"calibration applied":test.get("calibration_applied")})
        with tabs[3]:
            history_path=RESULTS/"metrics"/"production_run.json"
            run=_json(history_path,{}) or {}; stages=run.get("stages",{})
            if stages: st.dataframe(pd.DataFrame([{"stage":name,**value} for name,value in stages.items()]),hide_index=True,use_container_width=True)
            else: st.info("Training history artifact is unavailable.")
        with tabs[4]:
            st.write(f"**Selected:** {selected.get('name','Unavailable')} · **artifact:** `{selected.get('path','Unavailable')}`")
            ens=_json(MODELS/"ensemble"/"ensemble.json",{}) or {}
            if ens.get("members"): st.dataframe(pd.DataFrame(ens["members"]),hide_index=True,use_container_width=True)
            for name,item in candidates.items():
                with st.expander(name):
                    st.write({"architecture_type":item.get("kind"),"artifact":item.get("path"),"validation_metrics":item.get("metrics"),"calibration":item.get("calibration")})
    else: st.info("Held-out test evaluation artifact is unavailable; no test metrics are displayed.")


def prediction_history():
    _header("Prediction History", "Optional local metadata history. Uploaded images and raw image data are never stored here.")
    settings=_settings()
    opted=st.checkbox("Enable metadata-only history for predictions",value=bool(settings.get("save_history",False)),key="history_opt_in")
    if opted!=settings.get("save_history"):
        settings["save_history"]=opted; save_settings(settings)
    rows=list_predictions()
    if not rows: st.info("No stored prediction records. Enable the opt-in above from this page or choose metadata saving before a prediction."); return
    frame=pd.DataFrame(rows,columns=["id","timestamp","model","predicted_class","model_score","uncertain","inference_seconds"])
    frame["timestamp"]=pd.to_datetime(frame["timestamp"],utc=True,errors="coerce")
    left,right=st.columns(2)
    models=left.multiselect("Filter models",sorted(frame.model.unique()),default=sorted(frame.model.unique()))
    classes=right.multiselect("Filter predicted classes",sorted(frame.predicted_class.unique()),default=sorted(frame.predicted_class.unique()))
    uncertain=st.selectbox("Uncertainty status",["All","Flagged","Not flagged"])
    filtered=frame[frame.model.isin(models)&frame.predicted_class.isin(classes)]
    if uncertain=="Flagged": filtered=filtered[filtered.uncertain.astype(bool)]
    if uncertain=="Not flagged": filtered=filtered[~filtered.uncertain.astype(bool)]
    query=st.text_input("Search prediction ID",key="history_search")
    if query:
        try: filtered=filtered[filtered.id==int(query)]
        except ValueError: filtered=filtered.iloc[0:0]
    st.dataframe(filtered,hide_index=True,use_container_width=True)
    st.download_button("Export filtered CSV",filtered.to_csv(index=False),"prediction_history.csv","text/csv")
    ids=filtered.id.astype(int).tolist()
    if ids:
        chosen=st.selectbox("Record to remove",ids,key="history_delete_id")
        if st.button("Delete selected record",key="history_delete_one"):
            delete_prediction(int(chosen)); st.rerun()
    with st.expander("Clear all saved metadata"):
        confirm=st.checkbox("I understand this removes all local prediction history records.",key="history_clear_confirm")
        if st.button("Clear all history",disabled=not confirm,key="history_clear_all"):
            clear_history(); st.rerun()


def research_report_center():
    _header("Research Report Center", "Generate an in-memory report from an existing session prediction.")
    result=st.session_state.get("v2_last_result")
    if not result:
        st.info("Run an image prediction first, then return here to create its report. No image is stored by this page.")
        return
    st.write(f"Report source: **{result.get('predicted_name')}** · model **{result.get('model_name')}** · {result.get('timestamp_utc')}")
    include=st.checkbox("Include session image in the downloaded report",value=False,key="center_include_image")
    include_heat=st.checkbox("Include current explanation heatmap if available",value=False,key="center_include_heatmap")
    if st.button("Generate research report",type="primary",key="center_report_generate"):
        try:
            from src.advanced_report import build_research_pdf
            report=_json(RESULTS/"metrics"/"ensemble_selection.json",{}) or {}
            validation=report.get("validation_metrics") if result.get("model_name")=="ensemble" else registry().get("candidates",{}).get(result.get("model_name"),{}).get("metrics")
            heat=None; exp=st.session_state.get("v2_explanation")
            if include_heat and exp:
                buf=BytesIO(); Image.fromarray(exp["overlay"]).save(buf,format="PNG"); heat=buf.getvalue()
            data=st.session_state.get("v2_last_bytes") if include else None
            quality=None
            if data:
                rgb,_=decode_image(data); quality=image_quality_metrics(rgb)
            pdf=build_research_pdf(result,result.get("model_name","unknown"),validation,_json(TEST_METRICS,{}),data,quality,
                                   st.session_state.get("v2_last_segmentation",{}).get("descriptors"),heat)
            st.session_state.v2_report_pdf=pdf
        except Exception as exc: st.error(f"Report generation failed: {exc}")
    if st.session_state.get("v2_report_pdf"):
        st.download_button("Download PDF research analysis",st.session_state.v2_report_pdf,"dermascan_research_analysis.pdf","application/pdf",key="center_report_download")
        st.download_button("Download result JSON",json.dumps(result,indent=2),"dermascan_result.json","application/json",key="center_json_download")


def lesion_encyclopedia():
    _header("Skin Lesion Encyclopedia", "Static educational context for the seven HAM10000 categories.")
    details={"akiec":"The HAM10000 category includes actinic keratoses and intraepithelial carcinoma. These labels span precancerous and in-situ disease contexts.",
        "bcc":"Basal cell carcinoma is a common skin cancer arising from basal cells; clinical assessment is needed.",
        "bkl":"Benign keratosis-like lesions is a dataset category grouping several benign-appearing lesion types.",
        "df":"Dermatofibroma is a usually benign fibrous skin nodule.",
        "mel":"Melanoma is a malignant melanocytic tumor; concerning or changing lesions warrant prompt professional assessment.",
        "nv":"Melanocytic nevi are commonly called moles; appearance alone cannot establish diagnosis.",
        "vasc":"Vascular lesions involve blood vessels and include varied lesion types."}
    refs=[("American Academy of Dermatology: basal cell carcinoma","https://www.aad.org/public/diseases/skin-cancer/basal-cell-carcinoma"),
          ("American Academy of Dermatology: actinic keratosis","https://www.aad.org/public/diseases/skin-cancer/actinic-keratosis-overview"),
          ("American Academy of Dermatology: melanoma and ABCDE signs","https://www.aad.org/public/diseases/skin-cancer/types/common/melanoma/symptoms"),
          ("National Cancer Institute: melanoma","https://www.cancer.gov/types/skin/patient/melanoma-treatment-pdq"),
          ("International Skin Imaging Collaboration: HAM10000 dataset","https://doi.org/10.1038/sdata.2018.161")]
    for code,name in CLASS_NAMES.items():
        with st.expander(f"{code.upper()} · {name}"):
            st.write(details[code]); st.write("Model predictions cannot determine an individual's diagnosis or whether assessment is unnecessary.")
            st.caption("A qualified dermatologist can assess a new, changing, bleeding, symptomatic, or concerning lesion.")
    st.subheader("References")
    for label,url in refs: st.markdown(f"- [{label}]({url})")


def research_assistant():
    _header("Research Assistant", "Offline, curated project and methods reference. This is not a trained medical chatbot.")
    topics=sorted(FAQ)
    question=st.selectbox("Choose a research topic",topics,key="assistant_topic")
    st.markdown(FAQ[question])
    search=st.text_input("Search the offline reference",key="assistant_search")
    if search:
        found=[(topic,text) for topic,text in FAQ.items() if search.lower() in topic.lower() or search.lower() in text.lower()]
        if found:
            for topic,text in found: st.markdown(f"**{topic}**  \n{text}")
        else: st.info("No matching item in the curated offline reference.")
    st.caption("For individualized symptoms or care questions, use a qualified medical professional.")


def system_monitor():
    _header("System Monitor", "On-demand local resource snapshot. No continuous polling is used.")
    if st.button("Refresh system snapshot",key="system_refresh"): st.session_state.system_snapshot_time=time.time()
    import platform, psutil
    vm=psutil.virtual_memory(); disk=psutil.disk_usage(str(ROOT)); reg=registry()
    cpu=psutil.cpu_percent(interval=0.4)
    try:
        import tensorflow as tf
        tf_version=tf.__version__; gpus=[device.name for device in tf.config.list_physical_devices("GPU")]
    except Exception as exc: tf_version=f"Unavailable ({type(exc).__name__})"; gpus=[]
    try:
        import streamlit as streamlit_module
        streamlit_version=streamlit_module.__version__
    except Exception: streamlit_version="Unavailable"
    cols=st.columns(4); cols[0].metric("Operating system",platform.platform()); cols[1].metric("CPU cores",psutil.cpu_count(logical=True))
    cols[2].metric("CPU utilization",f"{cpu:.0f}%"); cols[3].metric("RAM usage",f"{vm.percent:.0f}%")
    cols=st.columns(3); cols[0].metric("RAM available",f"{vm.available/1024**3:.1f} / {vm.total/1024**3:.1f} GB"); cols[1].metric("Disk free",f"{disk.free/1024**3:.1f} GB"); cols[2].metric("Detected GPU",", ".join(gpus) if gpus else "Not detected")
    st.write({"Python":platform.python_version(),"TensorFlow":tf_version,"Streamlit":streamlit_version,
              "Registered production model count":len(model_options()),"Last inference seconds":(_json(RESULTS/"metrics"/"inference_verification.json",{}) or {}).get("prediction_seconds","Unavailable")})
    files=[]
    for name,item in reg.get("candidates",{}).items():
        path=MODELS/item.get("path","")
        if path.exists(): files.append({"model":name,"kind":item.get("kind"),"size_mb":round(path.stat().st_size/1024**2,2),"artifact":item.get("path")})
    st.dataframe(pd.DataFrame(files),hide_index=True,use_container_width=True)


def application_settings():
    _header("Application Settings", "Local display and privacy preferences. Model files and evaluation artifacts cannot be changed here.")
    settings=_settings()
    from src.localization import LANGUAGES
    settings["language"]=st.selectbox("Interface and report language",LANGUAGES,
        index=LANGUAGES.index(settings.get("language","English")) if settings.get("language","English") in LANGUAGES else 0,
        key="settings_language")
    settings["theme"]=st.selectbox("Theme",["Light","Dark"],index=["Light","Dark"].index(settings.get("theme","Light")),key="settings_theme")
    settings["chart_palette"]=st.selectbox("Chart palette",["teal","viridis","blues","sunset"],index=["teal","viridis","blues","sunset"].index(settings.get("chart_palette","teal")),key="settings_palette")
    choices=["Automatic best available"]+sorted(model_options())
    pref=settings.get("default_model","Automatic best available"); settings["default_model"]=st.selectbox("Default registered model",choices,index=choices.index(pref) if pref in choices else 0,key="settings_default_model")
    settings["heatmap_opacity"]=st.slider("Heatmap opacity",0.1,0.9,float(settings.get("heatmap_opacity",0.45)),0.05,key="settings_opacity")
    cmaps=["jet","turbo","magma","viridis"]
    settings["heatmap_colormap"]=st.selectbox("Heatmap colormap",cmaps,index=cmaps.index(settings.get("heatmap_colormap","jet")) if settings.get("heatmap_colormap","jet") in cmaps else 0,key="settings_colormap")
    settings["preview_width"]=st.slider("Image preview width",280,900,int(settings.get("preview_width",520)),20,key="settings_preview")
    settings["report_format"]=st.selectbox("Report format",["PDF","JSON","CSV"],key="settings_report_format")
    settings["save_history"]=st.checkbox("Opt in to metadata-only prediction history",value=bool(settings.get("save_history",False)),key="settings_history")
    settings["include_uploads_in_reports"]=st.checkbox("Allow uploaded image inclusion to be offered in reports",value=bool(settings.get("include_uploads_in_reports",False)),key="settings_image_reports")
    settings["developer_diagnostics"]=st.checkbox("Show developer diagnostics on Home Dashboard",value=bool(settings.get("developer_diagnostics",False)),key="settings_diagnostics")
    settings["retention_days"]=st.selectbox("Research case retention",[0,30,90,180,365],index=[0,30,90,180,365].index(int(settings.get("retention_days",0)) if int(settings.get("retention_days",0)) in [0,30,90,180,365] else 0),format_func=lambda x:"Keep until manually deleted" if x==0 else f"Flag cases after {x} days (manual cleanup only)",key="settings_retention")
    if st.button("Save preferences",type="primary",key="settings_save"):
        save_settings(settings); st.success("Preferences saved locally.")
    st.info("These preferences are stored locally under results/upgrade_v2/settings.json. No setting can overwrite a trained model or test report.")


def about_documentation():
    _header("About and Documentation", "DermaScan AI V3.0 Pro research application")
    st.markdown("""DermaScan AI is a local Streamlit research interface for seven HAM10000 categories. It uses only the production models and evaluation artifacts already stored in this project.

**Workflow:** validate a supported image → run a selected saved model → inspect seven model scores, uncertainty, quality and optional explanations → export a research report.

**Data and evaluation:** model selection was performed on the existing validation partition. Reported performance comes from the existing held-out test partition. The train/validation/test partitions are not changed by this application.

**Privacy:** image inference is local. Uploaded images are held in the current session only by default. Research case history requires a separate consent action; image retention requires its own additional consent. Existing prediction history remains metadata-only.

**Limits:** HAM10000 contains repeated lesions and lacks verified patient IDs. Pixel segmentation, image quality thresholds, ABCDE descriptors, Grad-CAM, and uncertainty flags are research aids. They do not establish image suitability, lesion boundaries, cancer risk, stage, prognosis, or diagnosis. This application is not a medical device.
""")
    st.subheader("Current production evaluation")
    metrics=_json(TEST_METRICS,{}) or {}
    if metrics:
        cols=st.columns(4); cols[0].metric("Test accuracy",f"{metrics['accuracy']:.1%}"); cols[1].metric("Test macro F1",f"{metrics['macro_f1']:.3f}")
        cols[2].metric("Balanced accuracy",f"{metrics['balanced_accuracy']:.3f}"); cols[3].metric("Melanoma sensitivity",f"{metrics['melanoma_sensitivity']:.3f}")
    else: st.info("Stored evaluation metrics unavailable.")
    from src.educational_content import EDUCATIONAL_REFERENCES
    st.subheader("Educational references")
    for title,url in EDUCATIONAL_REFERENCES.items(): st.markdown(f"- [{title}]({url})")
