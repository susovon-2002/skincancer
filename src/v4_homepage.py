"""DermaScan AI V4 examination-first Streamlit homepage.

Images and intermediate arrays remain in the active Streamlit session. The
existing registry-selected prediction pipeline is the only classifier used.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import base64
import copy
import json
import time
import uuid
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.safe_render import log_optional_error, optional_value, safe_dataframe, safe_plotly_chart
from PIL import Image

from src.config import CLASS_CODES, CLASS_NAMES, MODELS, RESULTS
from src.accuracy_explainer import explain_metric
from src.disease_knowledge import get_disease_knowledge
from src.disease_reasoning import summarize_result, validate_reasoning
from src.image_analysis import (abcde_descriptors, color_texture_features, decode_image,
                                dermoscopy_transform, image_quality_metrics, segment_lesion)
from src.ham_metadata import match_ham10000_metadata
from src.graph_interpretation import interpret_figure
from src.ui_pages import (_agreement_for, _infer_bytes, model_options, registry, selected_model)
from src.research_interpretation import build_report_sections
from src.structured_findings import validate_findings


NAVY = "#081C2C"
TEAL = "#0D9488"
CYAN = "#22D3EE"
SLATE = "#334155"


def _clear_examination():
    exam=_exam()
    old_key=exam.get("result_key")
    if old_key and "v2_inference_cache" in st.session_state:
        st.session_state.v2_inference_cache.pop(old_key,None)
    generation=int(exam.get("upload_generation",0))+1
    selected=exam.get("selected_model","Automatic best available")
    exam.clear()
    exam.update(upload_generation=generation,selected_model=selected,scan_status="ready")


def _exam() -> dict:
    """Return the sole session object holding this examination's data and outputs."""
    exam=st.session_state.setdefault("v4_exam",{})
    exam.setdefault("upload_generation",0)
    exam.setdefault("selected_model","Automatic best available")
    exam.setdefault("scan_status","ready")
    return exam


def _ensure_state():
    _exam()


def _patient_history_form(exam: dict):
    """Optional written context, before scan and independent of model inference."""
    history=exam.get("patient_history",{}) or {}
    st.markdown("### Optional patient history")
    with st.expander("Open the patient history questionnaire",expanded=False):
        st.caption("All fields are optional and session-local. These answers are not sent to the classifier and do not change its scores. Use the separate export-consent controls before including them in downloads.")
        yes_no_unknown=["Unknown","Yes","No"]
        sex_options=["Unknown","Female","Male","Intersex","Another / unspecified","Prefer not to say"]
        with st.form("v7_patient_history_form"):
            p1,p2,p3=st.columns(3)
            anonymous_id=p1.text_input("Anonymous patient ID (optional)",value=str(history.get("anonymous_patient_id") or ""))
            age_known=p2.checkbox("Provide age",value=history.get("age") is not None)
            age=p2.number_input("Age in years",min_value=0,max_value=120,value=int(history.get("age") or 0),disabled=not age_known)
            sex=p3.selectbox("Sex (reported)",sex_options,index=sex_options.index(history.get("sex")) if history.get("sex") in sex_options else 0)
            p4,p5,p6=st.columns(3)
            location=p4.text_input("Anatomical lesion location",value=str(history.get("location") or ""))
            duration=p5.text_input("Lesion duration",value=str(history.get("duration") or ""))
            diameter=p6.number_input("Reported lesion diameter (mm)",min_value=0.0,max_value=500.0,value=float(history.get("diameter_mm") or 0.0),step=0.1)
            st.markdown("**Reported changes**")
            q1,q2,q3=st.columns(3)
            size_changes=q1.text_input("Change in size",value=str(history.get("size_changes") or ""))
            shape_changes=q2.text_input("Change in shape",value=str(history.get("shape_changes") or ""))
            color_changes=q3.text_input("Change in color",value=str(history.get("color_changes") or ""))
            st.markdown("**Reported symptoms and history** · choose Unknown when not known")
            boolean_fields=[
                ("bleeding","Bleeding"),("pain","Pain"),("itching","Itching"),("crusting","Crusting"),
                ("ulceration","Ulceration"),("non_healing","Non-healing"),("previous_skin_cancer","Previous skin cancer"),
                ("family_history","Family history of skin cancer"),("sun_exposure","High or frequent sun exposure"),
                ("prior_assessment","Previous dermatologist assessment"),("prior_biopsy","Previous biopsy"),
            ]
            values={}
            for start in range(0,len(boolean_fields),4):
                cols=st.columns(4)
                for col,(key,label) in zip(cols,boolean_fields[start:start+4]):
                    old=str(history.get(key,"Unknown"))
                    col.selectbox(label,yes_no_unknown,index=yes_no_unknown.index(old) if old in yes_no_unknown else 0,key=f"v7_history_{key}")
            # Read widget state only after the form submits.
            observations=st.text_area("Additional observations (patient-reported)",value=str(history.get("additional_observations") or ""),height=90)
            submitted=st.form_submit_button("Save patient history")
        if submitted:
            for key,_ in boolean_fields:
                values[key]=st.session_state.get(f"v7_history_{key}","Unknown")
            exam["patient_history"]={
                "anonymous_patient_id":anonymous_id.strip() or None,
                "age":int(age) if age_known else None,
                "sex":None if sex=="Unknown" else sex,
                "location":location.strip() or None,
                "duration":duration.strip() or None,
                "diameter_mm":float(diameter) if diameter>0 else None,
                "size_changes":size_changes.strip() or None,
                "shape_changes":shape_changes.strip() or None,
                "color_changes":color_changes.strip() or None,
                **values,
                "prior_assessment":values.get("prior_assessment"),
                "additional_observations":observations.strip() or None,
            }
            st.rerun()


def _show_explained_figure(figure, *, key: str, height: int | None = None,
                           source: str = "Saved held-out test predictions",
                           limitation: str | None = None):
    """Show one interactive plot beside a trace-derived plain-language reading."""
    graph_col, text_col=st.columns([1.65,1],gap="medium",vertical_alignment="top")
    with graph_col:
        safe_plotly_chart(_chart_layout(figure,height) if height else _chart_layout(figure),
                        use_container_width=True,key=key,config={"responsive":True})
    explanation=interpret_figure(figure,data_source=source,limitation=limitation)
    with text_col:
        st.markdown(f"**{explanation['title']} — interpretation**")
        st.write(f"**What it measures:** {explanation['what_it_measures']}")
        st.write("**Actual results:** " + "; ".join(explanation["actual_results"][:5]))
        st.write("**Highest / lowest:** " + " ".join(explanation["highest_lowest"]))
        st.write(f"**Meaning:** {explanation['simple_meaning']}")
        st.caption(f"**Data source:** {explanation['data_source']} · **Limitations:** {explanation['limitations']}")


def _disease(code: str) -> str:
    return CLASS_NAMES.get(str(code).lower(), "Unavailable")


def _model_label(name: str) -> str:
    labels={
        "ensemble":"Candidate 1",
        "efficientnetb0":"Candidate 2",
        "mobilenetv3":"Candidate 3",
        "densenet121":"Candidate 4",
        "cnn":"Candidate 5",
        "xgboost_deep":"Candidate 6",
        "svm_rbf":"Candidate 7",
        "random_forest":"Candidate 8",
    }
    return labels.get(name,"Research model")


def _probability_rows(result: dict) -> pd.DataFrame:
    """Validate and format model output using the registry's canonical class order."""
    probs=result.get("probabilities", {})
    values=[float(probs.get(code,np.nan)) for code in CLASS_CODES]
    if len(values)!=7 or not np.isfinite(values).all() or np.any(np.asarray(values)<0) or not np.isclose(sum(values),1.0,atol=1e-5):
        raise ValueError("The production model did not return seven normalized class scores.")
    return pd.DataFrame({"Disease category":[_disease(c) for c in CLASS_CODES],
        "Code":[c.upper() for c in CLASS_CODES],"Model score":values})


def _scan_overlay(rgb: np.ndarray, label: str = "Processing uploaded image"):
    """Temporary CSS overlay; the source pixel array is never changed."""
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    buf = BytesIO(); image.save(buf, format="JPEG", quality=88)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    st.markdown(f"""
    <div class="v4-scan" role="status" aria-label="{label}">
      <img src="data:image/jpeg;base64,{encoded}" alt="Uploaded image being analyzed" />
      <div class="v4-grid"></div><div class="v4-corners"></div><div class="v4-beam"></div>
      <span class="v4-scan-tag"><i></i>{label}</span>
    </div>
    """, unsafe_allow_html=True)


def _probability_chart(result: dict, key: str):
    try: rows=_probability_rows(result)
    except (TypeError,ValueError):
        st.error("The seven category scores are unavailable or invalid."); return
    rows = rows.sort_values("Model score", ascending=True)
    fig = px.bar(rows, x="Model score", y="Disease category", orientation="h", range_x=[0, 1],
                 color="Model score", color_continuous_scale=["#CDEDEB", TEAL, NAVY],
                 hover_data={"Code": True, "Model score": ":.2%"})
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=12, b=12), coloraxis_showscale=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=SLATE), xaxis_title="Model score (not individual clinical risk)")
    safe_plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False, "responsive": True})


def _image_measurement_figures(feat: dict, quality: dict) -> dict:
    names=["Red","Green","Blue"]
    rows=[{"Bin":i,"Count":count,"Channel":names[j]} for j,hist in enumerate(feat["rgb_histograms"]) for i,count in enumerate(hist)]
    figures={"image_rgb_distribution":px.line(pd.DataFrame(rows),x="Bin",y="Count",color="Channel",title="RGB distribution")}
    hsvrows=[{"Bin":i,"Count":count,"Channel":["Hue","Saturation","Value"][j]} for j,hist in enumerate(feat["hsv_histograms"]) for i,count in enumerate(hist)]
    figures["image_hsv_distribution"]=px.line(pd.DataFrame(hsvrows),x="Bin",y="Count",color="Channel",title="HSV distribution")
    texture=feat.get("texture",{})
    figures["image_glcm_texture"]=px.bar(pd.DataFrame([{"Feature":k.replace("glcm_","").title(),"Value":v} for k,v in texture.items()]),x="Feature",y="Value",title="GLCM texture distribution")
    figures["image_lbp_histogram"]=px.bar(pd.DataFrame([{"Bin":i,"Count":v} for i,v in enumerate(feat["lbp_histogram"])]),x="Bin",y="Count",title="Local binary pattern")
    figures["image_dominant_colors"]=px.pie(pd.DataFrame([{"Region":f"RGB {p['rgb']}","Fraction":p["fraction"]} for p in feat["dominant_palette"]]),names="Region",values="Fraction",title="Dominant colors")
    brightness=quality.get("brightness_histogram",[])
    figures["image_brightness"]=px.bar(pd.DataFrame([{"Intensity bin":i,"Pixel count":v} for i,v in enumerate(brightness)]),x="Intensity bin",y="Pixel count",title="Image brightness distribution")
    return figures


def _image_download(image: np.ndarray, filename: str, label: str, key: str):
    buf = BytesIO(); Image.fromarray(np.asarray(image).astype(np.uint8)).save(buf, format="PNG")
    st.download_button(label, buf.getvalue(), filename, "image/png", key=key, use_container_width=True)


def _model_metrics(model: str) -> dict:
    return (registry().get("candidates", {}).get(model, {}) or {}).get("metrics", {}) or {}


@st.cache_resource(max_entries=1, show_spinner=False)
def _load_explanation_model(path: str, modified_ns: int):
    """Keep only the most recently requested explanation model in process memory."""
    import tensorflow as tf
    from src.dl_models import load_model
    return load_model(tf, MODELS / path, compile=False)


def _overview(result: dict, rgb: np.ndarray, metadata: dict, quality: dict):
    left, right = st.columns([0.92, 1.08], gap="large")
    with left:
        st.image(rgb, caption="Uploaded original · unmodified", use_container_width=True)
        st.caption(f"{metadata['width']} × {metadata['height']} px · {metadata['format']} · aspect ratio {metadata['aspect_ratio']:.3f}")
    with right:
        st.markdown(f"<div class='v4-result-kicker'>PRIMARY MODEL CLASSIFICATION</div><h2 class='v4-result-title'>{_disease(result['predicted_code'])}</h2><div class='v4-code'>{result['predicted_code'].upper()} · {result['probability']:.1%} model score</div>", unsafe_allow_html=True)
        st.caption("The score describes model output. It is not this person's probability of cancer or a confirmed clinical classification.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Uncertainty", "Review flagged" if result.get("uncertain") else "No configured flag")
        unc = result.get("uncertainty_details", {})
        c2.metric("Top-two margin", f"{float(unc.get('top_two_margin',0)):.3f}")
        c3.metric("Predictive entropy", f"{float(unc.get('entropy',0)):.3f} nats")
        st.markdown("**All seven class scores**")
        _probability_chart(result, "v4_probability_chart")
        tops = st.columns(3)
        for i, item in enumerate(result.get("top_three", [])[:3]):
            tops[i].markdown(f"<div class='v4-top-card'><b>#{i+1} · {item['code'].upper()}</b><br>{_disease(item['code'])}<br><strong>{float(item['probability']):.1%}</strong> model score</div>", unsafe_allow_html=True)
    if result.get("uncertain"):
        reasons = ", ".join(result.get("uncertainty_details", {}).get("reasons", [])) or "Existing uncertainty rule"
        st.warning(f"Unable to classify this image reliably under the configured uncertainty rule ({reasons}). This is a research model result; seek professional assessment for clinical concerns.")
    else:
        st.info("No configured uncertainty rule was triggered. That does not establish diagnostic certainty or rule out disease.")
    st.caption(f"Examination {st.session_state.v4_examination_id} · {result.get('timestamp_utc','')} · {result.get('calibration_status','Model score status unavailable')} · Image-quality heuristic: {quality.get('technical_status',quality.get('status','unavailable'))}")
    st.caption(f"Total analysis: {result.get('total_analysis_seconds',result.get('elapsed_seconds',0)):.2f} s · Clinical confirmation: not provided")
    xlsx_bytes=None
    try:
        from src.educational_content import DIFFERENTIAL_CONTEXT
        with st.expander("General category context · educational only"):
            st.write(DIFFERENTIAL_CONTEXT.get(result["predicted_code"],"Category description unavailable."))
            st.caption("This is general category information, not a clinical observation extracted from the uploaded image.")
    except Exception:
        pass
    try:
        metrics=json.loads((RESULTS/"metrics"/"test_metrics.json").read_text(encoding="utf-8"))
        with st.expander("Existing held-out cohort performance",expanded=False):
            st.caption("These stored image-level test metrics describe the evaluation cohort. They are not this image's reliability estimate.")
            recalls=metrics.get("per_class_recall",{})
            safe_dataframe(pd.DataFrame([{"Disease category":_disease(c),"Code":c.upper(),"Test recall":recalls.get(c)} for c in CLASS_CODES]),hide_index=True,use_container_width=True)
            st.caption(f"Accuracy {metrics.get('accuracy',float('nan')):.1%} · macro F1 {metrics.get('macro_f1',float('nan')):.3f} · balanced accuracy {metrics.get('balanced_accuracy',float('nan')):.3f} · n={metrics.get('n','unavailable')}")
    except Exception:
        pass


def _image_scan_tab(rgb: np.ndarray, metadata: dict, result_key: str):
    seg = st.session_state.get("v4_segmentation")
    enhanced = dermoscopy_transform(rgb, view="Original")
    cols = st.columns(3 if seg and seg.get("ok") else 2, gap="medium")
    cols[0].image(rgb, caption="Original uploaded image", use_container_width=True)
    resized = np.asarray(Image.fromarray(rgb).resize((224, 224), Image.Resampling.LANCZOS))
    cols[1].image(resized, caption="224 × 224 RGB resize preview · descriptive, not model internals", use_container_width=True)
    if seg and seg.get("ok"):
        cols[2].image(seg["overlay_full"], caption="Experimental contour and convex hull", use_container_width=True)
    st.caption("This preview documents an RGB resize. Model-specific normalization and any model-specific preprocessing remain inside the existing inference pipeline.")
    with st.expander("Optional display-only image enhancements"):
        choices = st.multiselect("Preview transformations", ["Hair removal", "CLAHE", "Grayscale", "Red channel", "HSV hue"], key="v4_transform_choices")
        if choices:
            previews = st.columns(min(3, len(choices)))
            for i, choice in enumerate(choices):
                view = choice if choice in {"Grayscale", "Red channel", "HSV hue"} else "Original"
                out = dermoscopy_transform(rgb, view=view, clahe=(choice == "CLAHE"), remove_hair=(choice == "Hair removal"))
                previews[i % len(previews)].image(out, caption=f"{choice} · display only", use_container_width=True)
        st.caption("Enhancements do not feed back into production inference.")
    if st.button("Create experimental segmentation", key="v4_make_seg"):
        try:
            st.session_state.v4_segmentation = segment_lesion(rgb, method="Otsu")
            st.session_state.v4_seg_key = result_key
            st.session_state.v4_abcde = None
            st.session_state.v4_color_texture = None
        except Exception as exc:
            log_optional_error("Optional image segmentation",exc)
            st.session_state.v4_segmentation = {"ok": False, "reason": "Segmentation unavailable."}
            st.session_state.v4_seg_key = result_key
    seg = st.session_state.get("v4_segmentation") if st.session_state.get("v4_seg_key") == result_key else None
    if seg:
        if seg.get("ok"):
            left, right = st.columns(2, gap="large")
            left.image(seg["mask_full"], caption="Experimental binary mask", use_container_width=True)
            right.image(seg["overlay_full"], caption="Image with contour and convex hull", use_container_width=True)
            st.caption(seg.get("note", "Experimental boundary only."))
            safe_dataframe(pd.DataFrame([{"Measurement": k.replace("_", " "), "Value": v, "Unit": "pixels or dimensionless"} for k, v in seg["descriptors"].items()]), hide_index=True, use_container_width=True)
            d1, d2 = st.columns(2)
            _image_download(seg["mask_full"], "dermascan_v4_mask.png", "Download mask PNG", "v4_dl_mask")
            _image_download(seg["overlay_full"], "dermascan_v4_contour.png", "Download contour PNG", "v4_dl_contour")
        else:
            st.info("Lesion-dependent measurements are unavailable: " + seg.get("reason", "No reliable segmentation."))


def _graphs_tab(rgb: np.ndarray, result_key: str):
    if st.session_state.get("v4_color_key") != result_key:
        st.session_state.v4_color_texture = None
    if st.button("Calculate color and texture descriptors", key="v4_calc_color_texture"):
        seg = st.session_state.get("v4_segmentation")
        mask = seg.get("mask_full") if seg and seg.get("ok") and st.session_state.get("v4_seg_key") == result_key else None
        try:
            st.session_state.v4_color_texture = color_texture_features(rgb, mask)
            st.session_state.v4_color_key = result_key
        except Exception as exc:
            log_optional_error("Optional color and texture analysis",exc)
            st.info("Color and texture analysis is unavailable; other examination sections remain available.")
    feat = st.session_state.get("v4_color_texture")
    if not feat:
        st.caption("Descriptors are calculated only after you request them. They are pixel statistics, not confirmed dermoscopic structures.")
        return
    spaces = st.selectbox("Histogram color space", ["RGB", "HSV", "LAB"], key="v4_hist_space")
    hist = feat[{"RGB":"rgb_histograms", "HSV":"hsv_histograms", "LAB":"lab_histograms"}[spaces]]
    hist_rows = [{"Bin": b, "Pixel count": count, "Channel": f"Channel {i+1}"} for i, row in enumerate(hist) for b, count in enumerate(row)]
    a,b,c = st.columns(3, gap="medium")
    a.plotly_chart(px.bar(pd.DataFrame(hist_rows), x="Bin", y="Pixel count", color="Channel", barmode="overlay", title=f"{spaces} color histogram"), use_container_width=True, config={"responsive":True})
    texture = feat.get("texture", {})
    tx = pd.DataFrame([{"Feature": k.replace("glcm_", "").title(), "Value": v} for k,v in texture.items()])
    if not tx.empty: b.plotly_chart(px.bar(tx, x="Feature", y="Value", title="GLCM texture statistics"), use_container_width=True, config={"responsive":True})
    palette = feat.get("dominant_palette", [])
    if palette:
        c.plotly_chart(px.pie(pd.DataFrame([{"Color cluster": f"RGB {p['rgb']}", "Pixel fraction": p["fraction"]} for p in palette]), names="Color cluster", values="Pixel fraction", title="Dominant color distribution"), use_container_width=True, config={"responsive":True})
    seg = st.session_state.get("v4_segmentation")
    if seg and seg.get("ok") and st.session_state.get("v4_seg_key") == result_key:
        st.image(feat.get("color_cluster_map"), caption="K-means color regions · exploratory", use_container_width=True)
        extra = st.columns(4)
        for col, key, title in zip(extra, ["hog_visualization", "sobel_visualization", "canny_visualization", "laplacian_visualization"], ["HOG", "Sobel response", "Canny edges", "Laplacian response"]):
            arr = np.asarray(feat[key]); arr = np.uint8(np.clip(np.abs(arr), 0, 255))
            col.image(arr, caption=title, use_container_width=True)
    safe_dataframe(pd.DataFrame([{"Feature":k.replace("_"," "),"Value":json.dumps(v,default=str)} for k,v in feat.items() if not isinstance(v,np.ndarray)]), hide_index=True, use_container_width=True)
    st.caption(feat.get("scope_note", "Mathematical descriptors only; not diagnostic evidence."))


def _abcde_tab(rgb: np.ndarray, result_key: str):
    seg = st.session_state.get("v4_segmentation")
    if not seg or st.session_state.get("v4_seg_key") != result_key:
        st.info("Create an experimental segmentation in the Image Scan tab before viewing image-derived A–D descriptors.")
        st.markdown("**E · Evolution:** requires dated images of the same lesion; it cannot be inferred from a single image.")
        return
    if not seg.get("ok"):
        st.info("ABCDE geometric observations unavailable: " + seg.get("reason", "Segmentation failed.")); return
    desc = st.session_state.get("v4_abcde")
    if desc is None:
        try: desc = abcde_descriptors(rgb, seg)
        except Exception as exc:
            log_optional_error("Optional ABCDE descriptors",exc)
            st.info("Image descriptors are unavailable; other examination sections remain available.")
            return
        st.session_state.v4_abcde = desc
    values = [
        ("A", "Asymmetry", f"Horizontal {desc.get('A_asymmetry_horizontal_0_1',0):.3f}; vertical {desc.get('A_asymmetry_vertical_0_1',0):.3f}", "Mask XOR / union across centered axes."),
        ("B", "Border", f"Irregularity {desc.get('B_border_irregularity',0):.3f}", "Contour perimeter relative to equal-area circle."),
        ("C", "Color", f"RGB standard deviations {desc.get('C_rgb_within_mask_std',[])}", "Pixel variation inside experimental mask."),
        ("D", "Diameter", f"{desc.get('D_maximum_diameter_pixels','Unavailable')} pixels", "Maximum span in source-image pixels; physical scale unavailable."),
        ("E", "Evolution", "Unavailable from one image", "Requires multiple dated images of the same lesion."),
    ]
    cols=st.columns(5, gap="small")
    for col,(letter,title,value,note) in zip(cols,values):
        col.markdown(f"<div class='v4-abcde'><span>{letter}</span><h4>{title}</h4><b>{value}</b><p>{note}</p></div>", unsafe_allow_html=True)
    st.caption(desc.get("note", "Educational descriptors only. No validated cancer risk score is calculated."))


def _explain_tab(rgb: np.ndarray, result: dict, result_key: str):
    dl_options = {name: path for name,path in model_options(include_ensemble=False).items() if path.suffix.lower() in {".keras", ".h5"}}
    dl_options=dict(sorted(dl_options.items(),key=lambda item:(item[0]!="cnn",item[0])))
    if not dl_options:
        st.info("No compatible saved convolutional neural model is available for Grad-CAM."); return
    explain_names=list(dl_options)
    default_explain=explain_names.index("cnn") if "cnn" in explain_names else 0
    model_name = st.selectbox("Saved neural model for explanation", explain_names, index=default_explain, format_func=_model_label, key="v4_gradcam_model")
    target = st.selectbox("Explanation class", CLASS_CODES, index=CLASS_CODES.index(result["predicted_code"]), format_func=lambda c:f"{c.upper()} · {_disease(c)}", key="v4_gradcam_target")
    opacity = st.slider("Heatmap overlay opacity", 0.1, 0.9, 0.45, 0.05, key="v4_gradcam_opacity")
    palette = st.selectbox("Heatmap palette", ["turbo", "jet", "magma", "viridis"], key="v4_gradcam_palette")
    if st.button("Generate actual Grad-CAM and Grad-CAM++", key="v4_run_gradcam"):
        try:
            import cv2
            import tensorflow as tf
            from src.gradcam import gradcam
            from src.gradcam_plus import gradcam_plus
            model_path=dl_options[model_name]
            model = _load_explanation_model(model_path.relative_to(MODELS).as_posix(),model_path.stat().st_mtime_ns)
            if not any(isinstance(layer, tf.keras.layers.Conv2D) for layer in model.layers):
                raise ValueError("This architecture does not expose a supported convolutional feature layer.")
            h, w = int(model.input_shape[1]), int(model.input_shape[2])
            model_image = np.asarray(Image.fromarray(rgb).resize((w,h), Image.Resampling.LANCZOS), dtype=np.float32)
            index = CLASS_CODES.index(target)
            hm = gradcam(model, model_image, class_index=index)
            hp = gradcam_plus(model, model_image, class_index=index)
            cmap = getattr(cv2, "COLORMAP_" + palette.upper(), cv2.COLORMAP_TURBO)
            def overlay(heat):
                scaled = cv2.resize(heat, (rgb.shape[1], rgb.shape[0]))
                color = cv2.applyColorMap(np.uint8(np.clip(scaled,0,1)*255), cmap)[...,::-1]
                return np.uint8(np.clip(rgb*(1-opacity)+color*opacity,0,255))
            st.session_state.v4_explanation = {"image_key":result_key,"model":model_name,"target":target,
                "heat":cv2.resize(hm,(rgb.shape[1],rgb.shape[0])),"heat_plus":cv2.resize(hp,(rgb.shape[1],rgb.shape[0])),
                "overlay":overlay(hm),"overlay_plus":overlay(hp)}
        except Exception as exc:
            log_optional_error("Optional explanation map",exc)
            st.warning("An explanation is unavailable for the selected candidate. Internal details are withheld.")
    exp = st.session_state.get("v4_explanation")
    if exp and exp.get("image_key") == result_key:
        cols=st.columns(3, gap="medium")
        cols[0].image(rgb, caption="Original image", use_container_width=True)
        cols[1].image(exp["heat"], caption=f"Grad-CAM heatmap · {_disease(exp['target'])}", use_container_width=True)
        cols[2].image(exp["overlay"], caption="Grad-CAM overlay", use_container_width=True)
        cols2=st.columns(3)
        cols2[0].image(exp["overlay_plus"], caption="Grad-CAM++ overlay", use_container_width=True)
        _image_download(exp["heat"], "dermascan_v4_gradcam.png", "Download Grad-CAM heatmap", "v4_dl_gradcam")
        _image_download(exp["overlay"], "dermascan_v4_gradcam_overlay.png", "Download Grad-CAM overlay", "v4_dl_gradcam_overlay")
        st.caption(f"Explanation source: {_model_label(exp['model'])} · target: {_disease(exp['target'])}. Heatmaps show model sensitivity and are not a lesion boundary or clinical evidence.")


def _comparison_tab(data: bytes, filename: str, result: dict):
    choices = list(model_options())
    if len(choices) < 2:
        st.info("Only one research candidate is available; comparison is unavailable."); return
    defaults = [result.get("model_name")] if result.get("model_name") in choices else []
    selected = st.multiselect("Available research candidates · runs sequentially", choices, default=defaults, format_func=_model_label, key="v4_comparison_models")
    if st.button("Compare selected candidates", key="v4_run_comparison"):
        try:
            st.session_state.v4_consensus = _agreement_for(data, filename, selected, result["image_sha256"])
            st.session_state.v4_consensus_key = result["image_sha256"] + ":" + ",".join(selected)
        except Exception: st.error("Candidate comparison could not be completed. Internal details are withheld.")
    payload = st.session_state.get("v4_consensus")
    if payload and st.session_state.get("v4_consensus_key") == result["image_sha256"] + ":" + ",".join(selected):
        rows = payload.get("rows", [])
        if rows:
            left,right=st.columns([1.1,.9], gap="large")
            table = pd.DataFrame([{ "Candidate":_model_label(r["model"]),
                "Prediction":f"{r['predicted_code'].upper()} · {_disease(r['predicted_code'])}",
                "Score":r["score"],"Inference seconds":r["seconds"],"Agrees with selected candidate":r.get("agrees_with_ensemble"),
                "Candidate contribution":r.get("weight"),"Validation macro F1":r.get("validation_macro_f1"),
                "Validation balanced accuracy":r.get("validation_balanced_accuracy")} for r in rows])
            with left: safe_dataframe(table, hide_index=True, use_container_width=True)
            melted = pd.DataFrame([{"Model":_model_label(r["model"]),"Disease":f"{c.upper()} · {_disease(c)}","Score":r["probabilities"][c]} for r in rows for c in CLASS_CODES])
            with right: safe_plotly_chart(px.bar(melted, x="Score", y="Disease", color="Model", barmode="group", orientation="h", range_x=[0,1]), use_container_width=True, config={"responsive":True})
            count = payload.get("agreement_count")
            st.caption(f"Predictions matching the selected category: {count if count is not None else 'unavailable'} / {payload.get('model_count',len(rows))}. Candidates may share data and failure modes; agreement is not independent confirmation.")


def _report_tab(result: dict, rgb: np.ndarray, metadata: dict, quality: dict, data: bytes, result_key: str):
    st.markdown("### Structured research interpretation")
    st.write(f"**Examination summary:** {st.session_state.v4_examination_id} · image {metadata['width']} × {metadata['height']} px · analyzed {result.get('timestamp_utc','Unavailable')}.")
    st.write(f"**Primary model output:** {_disease(result['predicted_code'])} ({result['predicted_code'].upper()}) at {result['probability']:.1%} model score using {_model_label(result.get('model_name','Unavailable'))}. This is not clinical confirmation.")
    alternatives = result.get("top_three",[])
    st.write("**Model-ranked alternatives:** " + ("; ".join(f"{_disease(x['code'])} ({x['probability']:.1%})" for x in alternatives[1:]) if len(alternatives)>1 else "Unavailable"))
    st.write(f"**Image quality observations:** brightness {quality.get('mean_brightness_0_255',0):.1f}/255; contrast SD {quality.get('contrast_std_0_255',0):.1f}; blur indicator {quality.get('laplacian_variance_blur_indicator',0):.1f}; technical flags: {', '.join(quality.get('technical_flags',[])) or 'none triggered by simple heuristics'}.")
    seg=st.session_state.get("v4_segmentation")
    if seg and seg.get("ok") and st.session_state.get("v4_seg_key")==result_key:
        st.write("**Experimental morphology:** " + "; ".join(f"{k.replace('_',' ')} {v}" for k,v in list(seg["descriptors"].items())[:10]) + ". Pixel measurements depend on this unverified mask.")
    else: st.write("**Morphology / ABCDE:** unavailable until a segmentation is requested and passes basic size checks. Evolution requires multiple dated images of the same lesion.")
    feat=st.session_state.get("v4_color_texture")
    if feat and st.session_state.get("v4_color_key")==result_key:
        st.write("**Color / texture descriptors:** " + json.dumps({k:v for k,v in feat.items() if k in {"rgb_mean","rgb_std","texture","shannon_entropy_gray","color_entropy"}}, default=str))
    else: st.write("**Color / texture descriptors:** not calculated for this examination.")
    unc=result.get("uncertainty_details",{})
    st.write(f"**Uncertainty:** {'configured review flag triggered' if result.get('uncertain') else 'no configured flag triggered'}; maximum score {unc.get('max_probability',result['probability']):.3f}; top-two margin {unc.get('top_two_margin',0):.3f}; entropy {unc.get('entropy',0):.3f} nats.")
    metrics_file=RESULTS/"metrics"/"test_metrics.json"
    try:
        tm=json.loads(metrics_file.read_text(encoding="utf-8"))
        st.write(f"**Existing held-out image-level evaluation:** accuracy {tm['accuracy']:.1%}; macro F1 {tm['macro_f1']:.3f}; balanced accuracy {tm['balanced_accuracy']:.3f}. These are cohort metrics, not the reliability of this examination.")
    except Exception: st.write("**Existing evaluation metrics:** unavailable in the local metrics file.")
    st.write("**Missing information:** validated dermoscopic acquisition status, calibrated physical scale, and dated prior views are not established from this image.")
    st.info("Changing, bleeding, non-healing, symptomatic, or otherwise concerning lesions warrant assessment by a qualified professional. A benign model label does not rule out skin cancer. This research software does not diagnose or prescribe treatment.")
    with st.expander("Downloads and image privacy"):
        include = st.checkbox("I consent to include this uploaded image in the downloaded PDF report", value=False, key=f"v4_report_image_consent_{st.session_state.v4_examination_id}")
        if st.button("Prepare PDF research report", key="v4_prepare_pdf"):
            try:
                from src.advanced_report import build_research_pdf
                tm=json.loads((RESULTS/"metrics"/"test_metrics.json").read_text(encoding="utf-8"))
                vm=_model_metrics(result.get("model_name", ""))
                exp=st.session_state.get("v4_explanation")
                heat=None
                if exp and exp.get("image_key")==result_key:
                    buf=BytesIO(); Image.fromarray(exp["overlay"]).save(buf,format="PNG"); heat=buf.getvalue()
                descriptors=seg.get("descriptors") if seg and seg.get("ok") and st.session_state.get("v4_seg_key")==result_key else None
                st.session_state.v4_pdf=build_research_pdf(result,_model_label(result.get("model_name","Unavailable")),vm,tm,
                    image_bytes=data if include else None,quality=quality,descriptors=descriptors,heatmap_png=heat)
            except Exception as exc:
                log_optional_error("Optional PDF report",exc)
                st.info("PDF report generation is unavailable; the rest of the result remains available.")
        if st.session_state.get("v4_pdf"):
            st.download_button("Download PDF research report", st.session_state.v4_pdf, "dermascan_v4_research_report.pdf", "application/pdf", key="v4_download_pdf")
        export={"examination_id":st.session_state.v4_examination_id,"timestamp":result.get("timestamp_utc"),
            "image_sha256":result["image_sha256"],"selected_candidate":_model_label(result.get("model_name","Unavailable")),
            "predicted_code":result["predicted_code"],"predicted_name":_disease(result["predicted_code"]),
            "model_score":result["probability"],"uncertain":result.get("uncertain"),
            "uncertainty_details":result.get("uncertainty_details"),"calibration_status":result.get("calibration_status"),
            "probabilities":{c:{"name":_disease(c),"score":result["probabilities"][c]} for c in CLASS_CODES},"quality":quality}
        st.download_button("Download result JSON", json.dumps(export,indent=2), "dermascan_v4_result.json", "application/json", key="v4_download_json")
        csv=pd.DataFrame([{"code":c.upper(),"disease":_disease(c),"model_score":result["probabilities"][c]} for c in CLASS_CODES])
        st.download_button("Download seven-class CSV",csv.to_csv(index=False),"dermascan_v4_probabilities.csv","text/csv",key="v4_download_csv")
        _image_download(rgb,"dermascan_v4_original.png","Download original image PNG","v4_dl_original")
        seg=st.session_state.get("v4_segmentation")
        if seg and seg.get("ok") and st.session_state.get("v4_seg_key")==result_key:
            _image_download(seg["overlay_full"],"dermascan_v4_contour.png","Download analysis contour PNG","v4_dl_report_contour")
        exp=st.session_state.get("v4_explanation")
        if exp and exp.get("image_key")==result_key:
            _image_download(exp["overlay"],"dermascan_v4_gradcam.png","Download Grad-CAM PNG","v4_dl_report_cam")
        archive=BytesIO()
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("result.json",json.dumps(export,indent=2))
            bundle.writestr("probabilities.csv",csv.to_csv(index=False))
            if st.session_state.get("v4_pdf"):
                bundle.writestr("research_report.pdf",st.session_state.v4_pdf)
            if include:
                bundle.writestr("original_image."+metadata["format"].lower(),data)
            seg=st.session_state.get("v4_segmentation")
            if seg and seg.get("ok") and st.session_state.get("v4_seg_key")==result_key:
                for name,array in (("segmentation_mask.png",seg["mask_full"]),("contour_overlay.png",seg["overlay_full"])):
                    image_buffer=BytesIO(); Image.fromarray(np.asarray(array).astype(np.uint8)).save(image_buffer,format="PNG")
                    bundle.writestr(name,image_buffer.getvalue())
            exp=st.session_state.get("v4_explanation")
            if exp and exp.get("image_key")==result_key:
                for name,array in (("gradcam_heatmap.png",exp["heat"]),("gradcam_overlay.png",exp["overlay"])):
                    image_buffer=BytesIO(); Image.fromarray(np.asarray(array).astype(np.uint8)).save(image_buffer,format="PNG")
                    bundle.writestr(name,image_buffer.getvalue())
            bundle.writestr("README.txt","DermaScan AI research export. The original image is included only when separately consented. Model scores are not a diagnosis or individual risk estimate.\n")
        st.download_button("Download examination ZIP bundle",archive.getvalue(),"dermascan_v4_examination.zip","application/zip",key="v4_download_zip")


def _automatic_gradcam(rgb: np.ndarray, predicted_code: str) -> dict:
    """Return a real CNN Grad-CAM result, or raise a precise capability error."""
    choices={name:path for name,path in model_options(include_ensemble=False).items()
             if path.suffix.lower() in {".keras", ".h5"} and name == "cnn"}
    if not choices:
        raise RuntimeError("No saved convolutional CNN is available for Grad-CAM.")
    import cv2
    import tensorflow as tf
    from src.gradcam import gradcam
    from src.gradcam_plus import gradcam_plus
    name="cnn"; path=choices[name]
    model=_load_explanation_model(path.relative_to(MODELS).as_posix(),path.stat().st_mtime_ns)
    if not any(isinstance(layer,tf.keras.layers.Conv2D) for layer in model.layers):
        raise RuntimeError(f"Saved {name} model does not expose a supported convolution layer.")
    height,width=int(model.input_shape[1]),int(model.input_shape[2])
    resized=np.asarray(Image.fromarray(rgb).resize((width,height),Image.Resampling.LANCZOS),dtype=np.float32)
    class_index=CLASS_CODES.index(predicted_code)
    cam=gradcam(model,resized,class_index=class_index)
    cam_plus=gradcam_plus(model,resized,class_index=class_index)
    def overlay(heat):
        scaled=cv2.resize(heat,(rgb.shape[1],rgb.shape[0]))
        colors=cv2.applyColorMap(np.uint8(np.clip(scaled,0,1)*255),cv2.COLORMAP_TURBO)[...,::-1]
        return np.uint8(np.clip(rgb*.55+colors*.45,0,255))
    return {"model":name,"target":predicted_code,
            "heat":cv2.resize(cam,(rgb.shape[1],rgb.shape[0])),
            "heat_plus":cv2.resize(cam_plus,(rgb.shape[1],rgb.shape[0])),
            "overlay":overlay(cam),"overlay_plus":overlay(cam_plus)}


def _build_inline_pdf(result: dict, quality: dict, segmentation: dict | None,
                      color_texture: dict | None, explanation: dict | None) -> bytes:
    from src.advanced_report import build_research_pdf
    metrics=_model_metrics(result.get("model_name", ""))
    test_metrics={}
    try: test_metrics=json.loads((RESULTS/"metrics"/"test_metrics.json").read_text(encoding="utf-8"))
    except (OSError,ValueError): pass
    descriptors=segmentation.get("descriptors") if segmentation and segmentation.get("ok") else None
    heat=None
    if explanation:
        stream=BytesIO(); Image.fromarray(explanation["overlay"]).save(stream,format="PNG"); heat=stream.getvalue()
    return build_research_pdf(result,_model_label(result.get("model_name","Unavailable")),metrics,
                              test_metrics,quality=quality,descriptors=descriptors,heatmap_png=heat)


def _chart_layout(fig, height: int = 290):
    fig.update_layout(height=height,margin=dict(l=8,r=8,t=35,b=12),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=11,color=SLATE),legend=dict(orientation="h",y=1.12))
    return fig


def v4_homepage():
    """Single-route examination page with one automatic, resumable session result."""
    _ensure_state(); exam=_exam(); candidates=model_options(); registry_choice=selected_model()
    chosen_default=registry_choice.get("name") or "Unavailable"
    st.markdown("""<style>
      .block-container{max-width:1740px;padding:1.05rem clamp(.7rem,2vw,1.8rem) 2rem}
      [data-testid="stFileUploader"]{background:#fff;border:1px dashed #0D9488;border-radius:14px;padding:.45rem}
      .v4-header{display:flex;align-items:center;justify-content:space-between;gap:1rem;background:linear-gradient(115deg,#081C2C,#103B51);padding:1rem 1.25rem;border-radius:18px;color:#fff;margin-bottom:.7rem}
      .v4-brand{font-size:1.5rem;line-height:1.2;font-weight:800}.v4-sub{color:#c9e5ec;font-size:.9rem;margin-top:.3rem}
      .v4-system{border:1px solid #6ee7d855;border-radius:999px;padding:.45rem .7rem;color:#baf7e9;font-size:.82rem;white-space:normal}
      .v4-scan{position:relative;overflow:hidden;border-radius:14px;background:#081c2c;line-height:0}
      .v4-scan img{display:block;width:100%;height:auto;max-height:620px;object-fit:contain}
      .v4-grid{position:absolute;inset:0;background-image:linear-gradient(#22d3ee10 1px,transparent 1px),linear-gradient(90deg,#22d3ee10 1px,transparent 1px);background-size:32px 32px;pointer-events:none}
      .v4-beam{position:absolute;left:0;right:0;top:-3px;height:4px;background:#22d3ee;box-shadow:0 0 16px 7px #22d3ee99;animation:v4scan 2.2s ease-in-out infinite alternate;pointer-events:none}
      .v4-corners{position:absolute;inset:10px;border:2px solid #22d3ee66;border-radius:6px;pointer-events:none}
      @keyframes v4scan{to{transform:translateY(610px)}}
      .v4-callout{padding:.9rem 1rem;border:1px solid #dce8ed;border-radius:14px;background:#fff;height:100%;overflow-wrap:anywhere}
      .v4-title{font-size:1.45rem;font-weight:800;color:#0b2434;line-height:1.25;overflow-wrap:anywhere}
      .v4-abcde{padding:.75rem;border:1px solid #dbe7ec;border-radius:12px;background:#fff;min-height:8rem;overflow-wrap:anywhere}
      @media(max-width:900px){div[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:.7rem!important}div[data-testid="stHorizontalBlock"]>div[data-testid="column"]{flex:1 1 calc(50% - .7rem)!important;min-width:min(100%,260px)!important}.v4-header{align-items:flex-start;flex-direction:column}}
      @media(max-width:560px){div[data-testid="stHorizontalBlock"]>div[data-testid="column"]{flex:1 1 100%!important;min-width:100%!important}.v4-brand{font-size:1.25rem}}
      @media(prefers-reduced-motion:reduce){.v4-beam{animation:none;top:50%;opacity:.45}}
    </style>""",unsafe_allow_html=True)
    st.markdown(f"<div class='v4-header'><div><div class='v4-brand'>◈ DermaScan AI PRO</div><div class='v4-sub'>Complete dermoscopic image research examination</div></div><div class='v4-system'>Local session · {_model_label(chosen_default)}</div></div>",unsafe_allow_html=True)
    st.caption("Research use only. Model output is not a diagnosis or patient-specific risk estimate. This tool is designed for dermoscopic images; ordinary photographs may be outside its validated domain.")
    try:
        _patient_history_form(exam)
    except Exception as exc:
        log_optional_error("Optional patient-history form",exc)
        exam.setdefault("errors", {})["patient_history"] = "Patient history form unavailable."
        st.info("The optional patient-history form is unavailable; image analysis can continue.")

    generation=int(exam.get("upload_generation",0))
    up_col,settings_col=st.columns([1.1,.9],gap="large",vertical_alignment="top")
    with up_col:
        st.markdown("#### Image upload")
        uploaded=st.file_uploader("Choose a JPG, PNG, or WebP image",type=["jpg","jpeg","png","webp"],key=f"v4_upload_{generation}")
    with settings_col:
        st.markdown("#### Examination settings")
        choices=["Automatic best available"]+sorted(candidates)
        saved_choice=exam.get("selected_model","Automatic best available")
        selected_name=st.selectbox("Production model",choices,index=choices.index(saved_choice) if saved_choice in choices else 0,format_func=lambda x: "Automatic selection" if x=="Automatic best available" else _model_label(x),key="v4_model_selector_v41")
        exam["selected_model"]=selected_name
        st.caption("Automatic uses the model selected in the existing production registry. The model comparison below is optional and runs sequentially.")
        start_scan=st.button("START COMPLETE AI SCAN",type="primary",use_container_width=True,disabled=uploaded is None or not candidates)
        clear_col,_=st.columns(2)
        if clear_col.button("Replace / clear image",key="v4_clear_exam_v41",use_container_width=True):
            _clear_examination(); st.rerun()
        if not candidates: st.error("No production model is available in the registry.")

    data=uploaded.getvalue() if uploaded is not None else None
    rgb=metadata=None; current_key=None
    if data is not None:
        try:
            rgb,metadata=decode_image(data)
            chosen=registry_choice.get("name") if selected_name=="Automatic best available" else selected_name
            current_key=f"{sha256(data).hexdigest()}:{chosen}"
            if exam.get("result_key")!=current_key:
                old_key=exam.get("result_key")
                saved_history=exam.get("patient_history",{})
                if old_key and "v2_inference_cache" in st.session_state: st.session_state.v2_inference_cache.pop(old_key,None)
                exam.clear(); exam.update(upload_generation=generation,selected_model=selected_name,
                    result_key=current_key,image_id=sha256(data).hexdigest(),image_bytes=data,filename=uploaded.name,
                    metadata=metadata,patient_history=saved_history,scan_status="ready",stage_log=[],errors={})
            if exam.get("metadata_match_key")!=current_key:
                exam["ham_metadata"]=match_ham10000_metadata(data,uploaded.name)
                exam["metadata_match_key"]=current_key
        except Exception as exc:
            log_optional_error("Image validation",exc)
            exam.clear(); exam.update(upload_generation=generation,selected_model=selected_name,scan_status="invalid",errors={"validation":str(exc)})
            st.error("Image validation failed. Check that the selected file is a supported image.")
    elif exam.get("image_bytes"):
        data=exam["image_bytes"]
        try: rgb,metadata=decode_image(data); current_key=exam.get("result_key")
        except Exception: st.error("The current session image could not be decoded.")
    else:
        st.info("Choose a dermoscopic image above to begin.")
        try:
            audit=json.loads((RESULTS/"dataset_audit.json").read_text(encoding="utf-8"))
            st.caption("Local reference audit is available.")
        except (OSError,ValueError): pass

    if start_scan and data is not None and rgb is not None and current_key:
        started=time.perf_counter(); exam["scan_status"]="running"; exam["stage_log"]=[]; exam["errors"]={}
        stage_area=st.empty(); progress=st.progress(0,text="Starting requested analysis")
        scan_area=st.empty()
        try:
            with scan_area.container(): _scan_overlay(rgb,"Analysis in progress")
        except Exception as exc:
            log_optional_error("Optional scan animation",exc)
            st.caption("The scan animation is unavailable; analysis will continue.")
        def stage(label, value):
            exam["stage_log"].append(label); stage_area.caption("Completed: " + " · ".join(exam["stage_log"]))
            progress.progress(value,text=label)
        try:
            _,checked_meta=decode_image(data); exam["metadata"]=checked_meta; stage("Image validated",.08)
            stage("Local reference records checked separately from model output",.11)
            quality=optional_value("image quality",lambda:image_quality_metrics(rgb),{},exam["errors"])
            exam["quality"]=quality
            stage("Image quality measured" if quality else "Image quality unavailable; continuing",.16)
            result=_infer_bytes(data,uploaded.name if uploaded else exam.get("filename","image.jpg"),selected_name)
            probs=[float(result.get("probabilities",{}).get(code,0)) for code in CLASS_CODES]
            if len(probs)!=7 or not np.isfinite(probs).all() or any(p<0 for p in probs) or not np.isclose(sum(probs),1,atol=1e-5):
                raise ValueError("Production output failed the seven-class normalized score check.")
            result["examination_id"]=exam.get("examination_id") or f"DS-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"
            exam["examination_id"]=result["examination_id"]; exam["result"]=result; stage("Production model inference and seven class scores verified",.52)
            fallback_segmentation={"ok":False,"reason":"Segmentation unavailable."}
            segmentation=optional_value("segmentation",lambda:segment_lesion(rgb,method="Otsu"),fallback_segmentation,exam["errors"])
            exam["segmentation"]=segmentation
            if segmentation.get("ok"):
                exam["abcde"]=optional_value("ABCDE descriptors",lambda:{"ok":True,**abcde_descriptors(rgb,segmentation)},
                    {"ok":False,"reason":"Image measurements unavailable."},exam["errors"])
                stage("Experimental boundary and image descriptors calculated",.66)
            else:
                exam["abcde"]={"ok":False,"reason":segmentation.get("reason","Segmentation unavailable.")}
                stage("Segmentation unavailable; classification retained",.66)
            exam["color_texture"]=optional_value("color and texture",lambda:color_texture_features(
                rgb,segmentation.get("mask_full") if segmentation.get("ok") else None),None,exam["errors"])
            stage("Color and texture descriptors calculated" if exam["color_texture"] else "Color and texture unavailable",.77)
            exam["explanation"]=optional_value("Grad-CAM",lambda:_automatic_gradcam(rgb,result["predicted_code"]),None,exam["errors"])
            stage("Supported explanation maps generated" if exam["explanation"] else "Supported Grad-CAM unavailable",.87)
            elapsed=time.perf_counter()-started; result["total_analysis_seconds"]=elapsed; exam["result"]=result
            exam["pdf"]=None; exam["docx"]=None
            stage("Structured report inputs prepared",.97)
            exam["elapsed_seconds"]=elapsed; exam["scan_status"]="complete"; progress.progress(1.0,text=f"Analysis complete in {elapsed:.2f} seconds")
            scan_area.empty(); st.rerun()
        except Exception as exc:
            log_optional_error("Production image inference",exc)
            exam["scan_status"]="failed"; exam["errors"]["inference"]=str(exc)
            st.error("The selected research candidate could not complete this analysis. Internal model details are withheld.")
        finally:
            scan_area.empty()

    if not (exam.get("result") and exam.get("result_key")==current_key and rgb is not None): return
    result=exam["result"]; quality=exam.get("quality",{}); seg=exam.get("segmentation",{}); feat=exam.get("color_texture"); exp=exam.get("explanation"); abcde=exam.get("abcde",{})
    descriptor=seg.get("descriptors",{}) if seg.get("ok") else {}
    st.markdown("### Scan status and processing stages")
    a,b,c=st.columns([1,1,2]); a.write("**Status**"); a.write("Complete" if exam.get("scan_status")=="complete" else exam.get("scan_status","ready").title()); b.metric("Elapsed",f"{exam.get('elapsed_seconds',result.get('elapsed_seconds',0)):.2f} s"); c.write("**Completed stages:** " + (" · ".join(exam.get("stage_log",[])) or "No scan has run yet."))
    if exam.get("errors"):
        with st.container(border=True):
            st.markdown("**Analysis limitations or errors**")
            for name,error in exam["errors"].items(): st.caption(f"{name.replace('_',' ').title()}: internal details are withheld; this analysis stage may be unavailable.")

    st.markdown("### Classification and uncertainty")
    c1,c2,c3=st.columns([1,1.4,1],gap="medium",vertical_alignment="top")
    with c1:
        if result.get("uncertain"):
            st.markdown("<div class='v4-callout'><div class='v4-title'>Unable to classify this image reliably</div></div>",unsafe_allow_html=True)
            st.warning("Tentative model output: " + _disease(result["predicted_code"]) + f" ({result['predicted_code'].upper()}) · {result['probability']:.1%} model score")
        else:
            st.markdown(f"<div class='v4-callout'><div class='v4-title'>{_disease(result['predicted_code'])}</div><b>{result['predicted_code'].upper()} · {result['probability']:.1%} model score</b></div>",unsafe_allow_html=True)
        st.caption(f"{_model_label(result.get('model_name','Unavailable'))} · {result.get('elapsed_seconds',0):.2f}s inference")
        st.caption(f"Examination {exam.get('examination_id','Unavailable')} · {result.get('timestamp_utc','Unavailable')} · clinical confirmation not provided")
        differential=optional_value("general category information",lambda:__import__(
            "src.educational_content",fromlist=["DIFFERENTIAL_CONTEXT"]).DIFFERENTIAL_CONTEXT.get(result["predicted_code"],"Unavailable"),
            "General category information is unavailable.",exam.setdefault("errors",{}))
        st.write("**General category information**"); st.write(differential)
    with c2:
        st.markdown("**Seven-class model scores**"); _probability_chart(result,"v4_probability_complete")
    with c3:
        unc=result.get("uncertainty_details",{})
        st.metric("Configured review flag","Triggered" if result.get("uncertain") else "Not triggered")
        st.metric("Top-two margin",f"{float(unc.get('top_two_margin',0)):.3f}"); st.metric("Entropy",f"{float(unc.get('entropy',0)):.3f} nats")
        st.caption(f"Calibration: {result.get('calibration_status','Unavailable')} · agreement requires the optional sequential model comparison below.")
        st.caption("A non-rejected result is not diagnostic certainty and does not rule out disease.")

    from src.disease_visualization import build_figures, class_error_analysis, load_evaluation
    evaluation=optional_value("held-out evaluation",load_evaluation,
        {"available":False,"reason":"Saved evaluation is unavailable."},exam.setdefault("errors",{}))
    predicted_code=result.get("predicted_code")
    error_analysis=optional_value("class error analysis",lambda:class_error_analysis(evaluation,predicted_code),
        {"available":False,"reason":"Class error analysis unavailable."},exam["errors"]) if predicted_code else {"available":False,"reason":"No predicted category."}
    knowledge=optional_value("disease information",lambda:get_disease_knowledge(predicted_code),
        {"name":"Disease information unavailable","definition":"This optional education section is unavailable.","characteristics":[],"symptoms":[],"risk_factors":[],"references":[]},exam["errors"]) if predicted_code in CLASS_CODES else {}
    reasoning=optional_value("structured interpretation",lambda:summarize_result(exam,evaluation),{"findings":[]},exam["errors"])
    reasoning_errors=optional_value("interpretation validation",lambda:validate_reasoning(reasoning),[],exam["errors"])
    report_sections=optional_value("research report sections",lambda:build_report_sections(exam,evaluation,knowledge,error_analysis),[],exam["errors"])
    report_mode=st.radio("Result presentation mode",["Simple Mode","Advanced Research Mode"],horizontal=True,key="v5_report_mode",help="Switching this view reuses the existing scan result; it does not run inference again.")
    st.markdown("## Disease Classification and Performance Intelligence")
    if evaluation.get("available"):
        rep=evaluation["classification_report"].get(predicted_code,{})
        overall=st.columns(4,gap="small")
        overall[0].metric("Held-out test accuracy",f"{evaluation['accuracy']:.1%}")
        overall[1].metric("Macro F1",f"{evaluation['macro_f1']:.3f}")
        overall[2].metric("Balanced accuracy",f"{evaluation['balanced_accuracy']:.3f}")
        overall[3].metric("Test images",f"{evaluation['n']:,}")
        specific=st.columns(3,gap="small")
        specific[0].metric(f"{CLASS_NAMES.get(predicted_code,'Predicted class')} · test precision",f"{float(rep.get('precision',float('nan'))):.3f}")
        specific[1].metric(f"{CLASS_NAMES.get(predicted_code,'Predicted class')} · test recall",f"{float(rep.get('recall',float('nan'))):.3f}")
        specific[2].metric(f"{CLASS_NAMES.get(predicted_code,'Predicted class')} · test F1",f"{float(rep.get('f1-score',float('nan'))):.3f}")
        st.caption("Evaluation results come from saved held-out reference predictions. They do not estimate whether this individual image is correctly classified.")
    else:
        st.info("Held-out disease performance metrics and confusion graphs are unavailable: " + evaluation.get("reason","saved evaluation data not found."))

    st.markdown("### Understanding Your AI Result")
    model_entry=registry().get("candidates",{}).get(result.get("model_name"),{})
    architecture=_model_label(result.get("model_name","Unavailable"))
    inference_time=float(result.get("elapsed_seconds") or 0.0)
    st.write(f"**Selected research model:** {architecture} | inference {inference_time:.2f} seconds.")
    st.write(f"**This image's score:** {float(result.get('probability',0)):.1%}. {explain_metric('model_score')}")
    if evaluation.get("available"):
        st.markdown(f"- **Overall accuracy ({evaluation['accuracy']:.1%}):** {explain_metric('accuracy')}\n- **Macro F1 ({evaluation['macro_f1']:.3f}):** {explain_metric('macro_f1')}\n- **Balanced accuracy ({evaluation['balanced_accuracy']:.3f}):** {explain_metric('balanced_accuracy')}\n- **{CLASS_NAMES.get(predicted_code,'Class')} precision ({float(rep.get('precision',0)):.3f}):** {explain_metric('precision')}\n- **{CLASS_NAMES.get(predicted_code,'Class')} recall ({float(rep.get('recall',0)):.3f}):** {explain_metric('recall')}\n- **{CLASS_NAMES.get(predicted_code,'Class')} F1 ({float(rep.get('f1-score',0)):.3f}):** {explain_metric('f1')}")
    unc=result.get("uncertainty_details",{})
    from src.uncertainty import summarize_uncertainty
    confidence_threshold,margin_threshold,entropy_fraction=summarize_uncertainty.__defaults__
    st.write(f"**Uncertainty rule:** flag when top score is below {confidence_threshold:.2f}, top-two margin below {margin_threshold:.2f}, or normalized entropy exceeds {entropy_fraction:.2f}. This run's observed score/margin/entropy are {float(unc.get('max_probability',result.get('probability',0))):.3f} / {float(unc.get('top_two_margin',0)):.3f} / {float(unc.get('entropy',0)):.3f} nats; rejection was {'triggered' if result.get('uncertain') else 'not triggered'}. {explain_metric('uncertainty')}")

    figures=optional_value("disease evaluation graphs",lambda:build_figures(evaluation,result.get("probabilities",{}),predicted_code,
        include_secondary=report_mode=="Advanced Research Mode"),{},exam["errors"]) if evaluation.get("available") else {}
    if figures:
        exam["graph_explanations"]={key:interpret_figure(fig,data_source="Saved held-out test predictions" if key not in {"top_three","current_scores","current_uncertainty"} else "Current production model output",limitation="Cohort or image pixel/model-score summary only; no chart is a diagnosis or personal clinical risk estimate.") for key,fig in figures.items() if hasattr(fig,"to_dict")}
        st.markdown("#### Main classification graph")
        if figures.get("top_three"):
            _show_explained_figure(figures["top_three"],key="v7_top_three_graph",height=300,source="Current production model output",limitation="Class scores summarize this model output only; they are not individual-image accuracy or disease probability.")
    if evaluation.get("available"):
        if report_mode=="Advanced Research Mode":
            st.markdown("#### Held-out model evaluation graphs")
            graph_sources={"per_class_metrics":"Saved held-out evaluation results","confusion":"Saved held-out evaluation results","normalized_confusion":"Saved held-out evaluation results","roc":"Saved held-out evaluation results","precision_recall":"Saved held-out evaluation results","calibration":"Saved held-out evaluation results","test_uncertainty":"Saved held-out evaluation scores","current_uncertainty":"Current model output","disease_confusion":"Saved held-out evaluation results"}
            graph_limits={"confusion":"Describes the held-out cohort, not this image or person.","normalized_confusion":"Rows are normalized within each true category; small supports can make proportions unstable.","calibration":"Descriptive bins from the saved test outputs; this chart does not fit or recalibrate the model.","roc":"Cohort-level ranking performance does not establish current-image correctness.","precision_recall":"Cohort-level precision and recall depend on saved evaluation sampling."}
            graph_order=[("per_class_metrics",370),("confusion",430),("normalized_confusion",430),("roc",370),("precision_recall",370),("calibration",370),("test_uncertainty",300),("current_uncertainty",300)]
            for key,height in graph_order:
                figure=figures.get(key)
                if figure:
                    _show_explained_figure(figure,key=f"v7_eval_{key}",height=height,
                        source=graph_sources.get(key,"Saved evaluation artifact"),limitation=graph_limits.get(key,"Descriptive test-cohort data; not an individual clinical result."))
            st.caption("ROC, precision-recall, and calibration curves are computed from the saved held-out prediction table. They are descriptive and are not refit or used to tune this model.")
            if figures.get("disease_confusion"):
                st.markdown(f"#### {CLASS_NAMES[predicted_code]} · held-out confusion analysis")
                counts=st.columns(4)
                for col,key,label in zip(counts,["tp","fp","fn","tn"],["True positives","False positives","False negatives","True negatives"]): col.metric(label,f"{error_analysis[key]:,}" if error_analysis.get("available") else "Unavailable")
                st.write(f"Correctly classified actual {CLASS_NAMES[predicted_code]} images: {error_analysis.get('tp','Unavailable')} / {error_analysis.get('support','Unavailable')}. Disease-specific test precision: {float(error_analysis.get('precision',float('nan'))):.3f}; recall: {float(error_analysis.get('recall',float('nan'))):.3f}; specificity: {float(error_analysis.get('specificity',float('nan'))):.3f}.")
                if error_analysis.get("most_common_missed_as"): st.write("Most common missed-as categories: " + "; ".join(f"{CLASS_NAMES[x['code']]} ({x['count']})" for x in error_analysis["most_common_missed_as"]))
                if error_analysis.get("false_positive_sources"): st.write("Common false-positive sources for this category: " + "; ".join(f"{CLASS_NAMES[x['code']]} ({x['count']})" for x in error_analysis["false_positive_sources"]))
                st.caption("Counts describe the held-out test images. They do not describe this current image or person.")
        else:
            st.markdown(f"**{CLASS_NAMES.get(predicted_code,'Predicted class')} historical test results:** precision {float(rep.get('precision',float('nan'))):.3f} · recall {float(rep.get('recall',float('nan'))):.3f} · F1 {float(rep.get('f1-score',float('nan'))):.3f}. These are cohort measurements, not current-image accuracy.")

    st.markdown("### Disease information and measured image evidence")
    general_col,evidence_col=st.columns(2,gap="large",vertical_alignment="top")
    with general_col:
        st.markdown(f"**General education · {knowledge.get('name','Unavailable')}**")
        st.write(knowledge.get("definition","No educational entry is available for this category."))
        st.write("**General characteristics:** " + ("; ".join(knowledge.get("characteristics",[])) or "Unavailable"))
        st.write("**Symptoms / risk context:** " + ("; ".join(knowledge.get("symptoms",[]))+" · "+"; ".join(knowledge.get("risk_factors",[]))))
        st.caption("These are general educational facts for a category; they are not findings from the uploaded image.")
        for reference in knowledge.get("references",[]): st.markdown(f"[{reference['title']} · {reference['publisher']}](<{reference['url']}>) · checked {reference['checked_on']}")
    with evidence_col:
        st.markdown("**Image-derived observations · experimental**")
        descriptor=seg.get("descriptors",{}) if seg.get("ok") else {}
        evidence_rows=[
            {"Observation":"Shape / geometry","Recorded value":f"circularity {descriptor.get('circularity','Unavailable')}; eccentricity {descriptor.get('eccentricity','Unavailable')}","Method":"Experimental segmentation descriptors","Availability":"Available" if seg.get("ok") else "Unavailable","Limitations":"Pixel geometry, not clinical morphology; mask unverified."},
            {"Observation":"Border","Recorded value":descriptor.get("contour_irregularity","Unavailable"),"Method":"Contour perimeter relative to equal-area circle","Availability":"Available" if seg.get("ok") else "Unavailable","Limitations":"Not a clinician-assessed border feature."},
            {"Observation":"Color","Recorded value":feat.get("rgb_mean","Unavailable") if feat else "Unavailable","Method":feat.get("region_scope","No feature extraction") if feat else "Unavailable","Availability":"Available" if feat else "Unavailable","Limitations":"Pixel statistics, not clinical colors."},
            {"Observation":"Texture","Recorded value":feat.get("texture","Unavailable") if feat else "Unavailable","Method":"GLCM image statistics","Availability":"Available" if feat else "Unavailable","Limitations":"Not histology or a dermoscopic sign."},
            {"Observation":"Asymmetry","Recorded value":{k:exam.get('abcde',{}).get(k) for k in ('A_asymmetry_horizontal_0_1','A_asymmetry_vertical_0_1')} if exam.get('abcde',{}).get('ok') else "Unavailable","Method":"Experimental mask comparison across centered axes","Availability":"Available" if exam.get('abcde',{}).get('ok') else "Unavailable","Limitations":"No ABCDE risk score."},
            {"Observation":"Diameter / evolution","Recorded value":f"{exam.get('abcde',{}).get('D_maximum_diameter_pixels','Unavailable')} px; evolution unavailable from one image","Method":"Image-space span; no scale","Availability":"Pixel diameter only" if exam.get('abcde',{}).get('ok') else "Unavailable","Limitations":"No physical scale or prior dated images."},
        ]
        safe_dataframe(pd.DataFrame(evidence_rows),hide_index=True,use_container_width=True)
        if seg.get("ok"): st.image(seg["overlay_full"],caption="Supporting experimental segmentation overlay",use_container_width=True)
        else: st.caption("No segmentation support image is available.")

    st.markdown("### Image views")
    # This is the same RGB resize that the production inference helpers pass to
    # the model before any architecture-internal preprocessing layers.
    preprocessed=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.LANCZOS),dtype=np.uint8)
    row=st.columns(3,gap="medium")
    row[0].image(rgb,caption=f"Original · {exam.get('filename','image')} · {metadata['width']} × {metadata['height']} px · {metadata['format']} · {len(data)} bytes · {metadata['aspect_ratio']:.4f} aspect",use_container_width=True)
    row[1].image(preprocessed,caption="Production 224 × 224 RGB model input before architecture-internal preprocessing",use_container_width=True)
    if seg and seg.get("ok"): row[2].image(seg["overlay_full"],caption="Experimental lesion boundary and convex hull",use_container_width=True)
    else: row[2].info("Lesion boundary unavailable: " + seg.get("reason","Scan has not produced a valid segmentation."))
    if metadata: st.caption(f"Full file name: {exam.get('filename','image')} · dimensions {metadata['width']} × {metadata['height']} pixels · exact size {len(data)} bytes ({len(data)/1024:.2f} KiB) · format {metadata['format']} · aspect ratio {metadata['aspect_ratio']:.5f}")
    with st.expander("Optional image transformation previews"):
        st.caption("Previews are exploratory only. The displayed transforms are not used to change the saved production model output.")
        transform_choices=st.multiselect("Choose previews",["Hair removal","CLAHE","Grayscale","Red channel","HSV hue"],key=f"v7_transforms_{result.get('image_sha256','image')}")
        if transform_choices:
            transform_cols=st.columns(min(3,len(transform_choices)))
            for index,choice in enumerate(transform_choices):
                try:
                    if choice in {"Red channel","HSV hue"}:
                        import cv2
                        transformed=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)[...,0] if choice=="HSV hue" else rgb[...,0]
                    else:
                        transformed=dermoscopy_transform(rgb,view="Grayscale" if choice=="Grayscale" else "Original",clahe=choice=="CLAHE",remove_hair=choice=="Hair removal")
                    transform_cols[index%len(transform_cols)].image(transformed,caption=f"{choice} · preview only",use_container_width=True)
                except Exception as exc:
                    log_optional_error(f"{choice} image preview",exc)
                    transform_cols[index%len(transform_cols)].info(f"{choice} preview unavailable.")

    st.markdown("### Segmentation and supported model explanations")
    row=st.columns(3,gap="medium")
    if seg and seg.get("ok"): row[0].image(seg["mask_full"],caption="Experimental segmentation mask",use_container_width=True)
    else: row[0].info("Segmentation mask unavailable.")
    if exp:
        row[1].image(exp["heat"],caption=f"Grad-CAM heatmap · {_disease(exp['target'])}",use_container_width=True)
        row[2].image(exp["overlay"],caption="Grad-CAM overlay",use_container_width=True)
        st.image(exp["overlay_plus"],caption="Grad-CAM++ overlay",use_container_width=True)
        st.caption(f"Explanation from saved {exp['model']} weights. Heatmaps show model sensitivity, not lesion boundaries or clinical evidence.")
    else:
        row[1].info("Grad-CAM unavailable: " + exam.get("errors",{}).get("gradcam","No supported Grad-CAM output.")); row[2].info("Grad-CAM overlay unavailable.")

    st.markdown("### Color, texture, and edges")
    row=st.columns(3,gap="medium")
    if feat:
        row[0].image(feat["color_cluster_map"],caption="K-means color regions · exploratory",use_container_width=True)
        row[1].image(feat["hog_visualization"],caption="HOG texture visualization",use_container_width=True)
        row[2].image(feat["canny_visualization"],caption="Canny edge map",use_container_width=True)
    else:
        for col in row: col.info("Descriptor unavailable: " + exam.get("errors",{}).get("color_texture","not calculated"))

    st.markdown("### Interactive image measurements")
    if feat:
        image_figures=optional_value("image measurement graphs",lambda:_image_measurement_figures(feat,quality),{},exam["errors"])
        if not image_figures:
            st.info("Interactive image measurement graphs are unavailable; measured image data and other sections remain available.")
        graph_explanations=optional_value("image graph interpretations",lambda:{key:interpret_figure(fig,data_source="Current uploaded image pixel analysis",limitation="Exploratory pixel statistics only; these charts do not identify clinical colors, tissue features, or diagnoses.") for key,fig in image_figures.items()},{},exam["errors"])
        exam.setdefault("graph_explanations",{}).update(graph_explanations)
        for key,figure in image_figures.items():
            _show_explained_figure(figure,key=f"v7_{key}",height=310,source="Current uploaded image pixel analysis",limitation="Exploratory pixel statistics only; these charts do not identify clinical colors, tissue features, or diagnoses.")
        figures.update(image_figures)
        qcols=st.columns(4,gap="small")
        qcols[0].metric("Mean brightness",f"{quality.get('mean_brightness_0_255',float('nan')):.1f}/255")
        qcols[1].metric("Contrast SD",f"{quality.get('contrast_std_0_255',float('nan')):.1f}")
        qcols[2].metric("Blur indicator",f"{quality.get('laplacian_variance_blur_indicator',float('nan')):.1f}")
        qcols[3].metric("Edge density",f"{quality.get('edge_density_percent',float('nan')):.1f}%")
    else: st.info("Interactive color and texture graphs are unavailable because descriptor calculation failed.")

    st.markdown("### Experimental morphology and ABCDE")
    left,right=st.columns([1.2,1],gap="large",vertical_alignment="top")
    with left:
        if seg and seg.get("ok"):
            desc=seg.get("descriptors",{}); safe_dataframe(pd.DataFrame([{"Measurement":k.replace("_"," ").title(),"Value":json.dumps(v) if isinstance(v,(list,dict)) else v,"Unit":"pixels" if "pixel" in k else "dimensionless"} for k,v in desc.items() if not isinstance(v,np.ndarray)]),hide_index=True,use_container_width=True)
            geometry={k.replace("_"," ").title():float(v) for k,v in desc.items() if isinstance(v,(float,int)) and np.isfinite(v) and ("axis" in k or "diameter" in k or "perimeter" in k or "area" in k)}
            if geometry:
                geometry_fig=px.bar(pd.DataFrame([{"Measurement":k,"Pixels":v} for k,v in geometry.items()]),x="Measurement",y="Pixels",title="Experimental lesion geometry · pixel units")
                figures["image_geometry"]=geometry_fig
                explanation=interpret_figure(geometry_fig,data_source="Experimental single-image segmentation descriptors",limitation="Unverified mask pixel geometry; not physical dimensions or a clinical measurement.")
                exam.setdefault("graph_explanations",{})["image_geometry"]=explanation
                _show_explained_figure(geometry_fig,key="v7_image_geometry",height=330,source="Experimental single-image segmentation descriptors",limitation="Unverified mask pixel geometry; not physical dimensions or a clinical measurement.")
            st.caption("These are experimental pixel-space descriptors from an unverified segmentation. Physical size requires calibration.")
        else: st.info("Lesion-dependent measurements unavailable: " + (seg or {}).get("reason","segmentation did not succeed."))
    with right:
        if abcde and abcde.get("ok"):
            vals=[("A","Asymmetry",f"Horizontal {abcde.get('A_asymmetry_horizontal_0_1','Unavailable')}; vertical {abcde.get('A_asymmetry_vertical_0_1','Unavailable')}"),("B","Border",str(abcde.get("B_border_irregularity","Unavailable"))),("C","Color",str(abcde.get("C_rgb_within_mask_std","Unavailable"))),("D","Diameter",f"{abcde.get('D_maximum_diameter_pixels','Unavailable')} pixels"),("E","Evolution","Requires multiple dated images")]
            sub=st.columns(2)
            for i,(letter,title,value) in enumerate(vals): sub[i%2].markdown(f"<div class='v4-abcde'><b>{letter} · {title}</b><br>{value}</div>",unsafe_allow_html=True)
            st.caption(abcde.get("note","Experimental descriptors only; no validated risk score."))
        else: st.info("ABCDE descriptors unavailable: " + (abcde or {}).get("reason","not calculated."))

    st.markdown("### Optional model comparison and alternatives")
    left,right=st.columns([1.25,.75],gap="large",vertical_alignment="top")
    with left:
        choices_compare=sorted(candidates)
        selected_compare=st.multiselect("Available candidates to compare (runs sequentially)",choices_compare,default=[result.get("model_name")] if result.get("model_name") in choices_compare else [],format_func=_model_label,key="v4_compare_v41")
        if st.button("Run optional sequential comparison",key="v4_compare_run_v41",disabled=not selected_compare):
            try: exam["comparison"]=_agreement_for(data,exam.get("filename","image.jpg"),selected_compare,result["image_sha256"])
            except Exception: exam["errors"]["comparison"]="Candidate comparison failed."; st.error("Candidate comparison failed. Internal details are withheld.")
        payload=exam.get("comparison")
        if payload and payload.get("rows"):
            rows=payload["rows"]; safe_dataframe(pd.DataFrame([{"Model":_model_label(r["model"]),"Prediction":f"{r['predicted_code'].upper()} · {_disease(r['predicted_code'])}","Score":r["score"],"Seconds":r["seconds"],"Agrees":r.get("agrees_with_ensemble")} for r in rows]),hide_index=True,use_container_width=True)
            comparison_scores=pd.DataFrame([{"Model":_model_label(r["model"]),"Disease category":_disease(code),"Model score":float(r["probabilities"][code])} for r in rows for code in CLASS_CODES])
            comparison_fig=px.bar(comparison_scores,x="Model score",y="Disease category",color="Model",barmode="group",orientation="h",range_x=[0,1],title="Sequential candidate score comparison")
            figures["model_comparison"]=comparison_fig
            exam.setdefault("graph_explanations",{})["model_comparison"]=interpret_figure(comparison_fig,data_source="Current image output from sequential candidates",limitation="Candidates may share data and errors; agreement is not independent confirmation.")
            _show_explained_figure(comparison_fig,key="v7_model_comparison",height=390,source="Current image output from sequential candidates",limitation="Candidates may share data and errors; agreement is not independent confirmation.")
            consensus_matrix=np.asarray([[int(r["predicted_code"]==code) for code in CLASS_CODES] for r in rows],dtype=int)
            consensus_fig=go.Figure(go.Heatmap(z=consensus_matrix,x=[CLASS_NAMES[c] for c in CLASS_CODES],y=[_model_label(r["model"]) for r in rows],zmin=0,zmax=1,colorscale=[[0,"#EDF2F7"],[1,TEAL]],showscale=False,hovertemplate="%{y}<br>%{x}<br>predicted=%{z}<extra></extra>"))
            consensus_fig.update_layout(title="Candidate predictions by disease category",xaxis_title="Predicted category",yaxis_title="Candidate",height=max(220,90*len(rows)),margin=dict(l=10,r=10,t=44,b=100))
            figures["model_agreement"]=consensus_fig
            exam.setdefault("graph_explanations",{})["model_agreement"]=interpret_figure(consensus_fig,data_source="Current image predictions from sequential candidates",limitation="This binary agreement display compares candidate outputs; it does not measure clinical correctness.")
            _show_explained_figure(consensus_fig,key="v7_model_agreement",height=max(220,90*len(rows)),source="Current image predictions from sequential candidates",limitation="This binary agreement display compares candidate outputs; it does not measure clinical correctness.")
            st.caption(f"Agreement with selected category: {payload.get('agreement_count','Unavailable')} / {payload.get('model_count',len(rows))}. Agreement is not independent confirmation.")
        else: st.caption("No comparison has been requested. Comparison is optional to limit extra compute and memory use.")
    with right:
        top=result.get("top_three",[])
        for i,item in enumerate(top[:3],1): st.markdown(f"**#{i} · {item['code'].upper()} — {_disease(item['code'])}** · {float(item['probability']):.1%} model score")
        if len(top)<3: st.caption("Fewer than three alternatives were supplied by the production model.")

    st.markdown("## Structured research interpretation")
    st.caption("The report separates model output, measured image features, patient-reported information, evaluation-cohort statistics, and general education.")
    exam["report_evaluation"]={key:evaluation.get(key) for key in ("model","split","n","accuracy","macro_f1","balanced_accuracy","macro_roc_auc_ovr")} if evaluation.get("available") else None
    reasoning=optional_value("final structured report interpretation",lambda:summarize_result(exam,evaluation),{"findings":[]},exam["errors"])
    report_findings=reasoning.get("findings",[])
    validation_errors=optional_value("final report validation",lambda:validate_reasoning(reasoning)+validate_findings(report_findings),["Report validation unavailable."],exam["errors"])
    if validation_errors:
        st.error("Report validation blocked one or more incomplete findings: " + "; ".join(validation_errors))
    report_sections=optional_value("displayed report sections",lambda:build_report_sections(exam,evaluation,knowledge,error_analysis),[],exam["errors"])
    if not report_sections:
        st.info("Structured research sections are unavailable; the classification and image-analysis sections remain available.")
    displayed_sections=report_sections if report_mode=="Advanced Research Mode" else [s for s in report_sections if s["number"] in {"01","02","03","04","06","08","09","10","11","15"}]
    for section in displayed_sections:
        with st.container(border=True):
            st.markdown(f"### SECTION {section['number']} — {section['title']}")
            for item in section.get("items",[]): st.markdown(f"- {item}")
    if report_mode=="Simple Mode": st.caption("Switch to Advanced Research Mode above to view all 15 report sections, saved-cohort disease graphs, and technical error analysis.")

    with st.expander("Optional interactive 3D pixel-intensity surface"):
        st.caption("Shows grayscale pixel intensity after downsampling for display. Height is pixel intensity, not tissue depth or lesion elevation.")
        if st.button("Render 3D intensity surface",key="v4_3d_surface_v41"):
            try:
                import cv2
                gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                surface=cv2.resize(gray,(48,48),interpolation=cv2.INTER_AREA)
                yy,xx=np.mgrid[0:surface.shape[0],0:surface.shape[1]]
                safe_plotly_chart(go.Figure(data=[go.Surface(x=xx,y=yy,z=surface,colorscale="Viridis",colorbar={"title":"Intensity"})]).update_layout(title="Downsampled grayscale pixel intensity",scene={"xaxis_title":"X pixel bin","yaxis_title":"Y pixel bin","zaxis_title":"Intensity (0–255)"},height=520,margin=dict(l=0,r=0,t=48,b=0)),use_container_width=True,config={"responsive":True})
            except Exception: st.error("The optional surface view is unavailable.")

    st.markdown("### Download examination files")
    include_images=st.checkbox("Include uploaded and derived images in reports (I consent)",value=False,key=f"v5_report_image_consent_{exam.get('examination_id','new')}")
    include_history=st.checkbox("Include patient-reported history in downloaded reports and exports (I consent)",value=False,key=f"v7_report_history_consent_{exam.get('examination_id','new')}")
    include_dataset_record=False
    report_exam=copy.deepcopy(exam)
    if not include_history:
        report_exam["patient_history"]={}
    report_exam["ham_metadata"]={}
    download_sections=optional_value("download report sections",lambda:build_report_sections(report_exam,evaluation,knowledge,error_analysis),[],exam["errors"])
    download_reasoning=optional_value("download report interpretation",lambda:summarize_result(report_exam,evaluation),{"findings":[]},exam["errors"])
    download_findings=download_reasoning.get("findings",[])
    report_signature={"exam":exam.get("examination_id"),"image":result.get("image_sha256"),"probabilities":result.get("probabilities"),"history":report_exam.get("patient_history"),"metrics":exam.get("report_evaluation"),"sections":download_sections,"image_consent":include_images}
    signature=sha256(json.dumps(report_signature,sort_keys=True,default=str).encode("utf-8")).hexdigest()
    if not (validate_reasoning(download_reasoning)+validate_findings(download_findings)) and exam.get("report_signature")!=signature:
        report_images={}
        if include_images:
            def _png(array,normalize=False):
                arr=np.asarray(array)
                if normalize and arr.size and float(np.nanmax(arr))<=1.0: arr=np.clip(arr,0,1)*255
                output=BytesIO(); Image.fromarray(np.uint8(np.clip(arr,0,255))).save(output,format="PNG"); return output.getvalue()
            report_images["Original uploaded image"]=_png(rgb)
            report_images["224 by 224 RGB model input"]=_png(np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.LANCZOS)))
            if seg.get("ok"): report_images["Experimental segmentation overlay"]=_png(seg["overlay_full"])
            if exp:
                report_images["Grad-CAM heatmap"]=_png(exp["heat"],normalize=True)
                report_images["Grad-CAM overlay"]=_png(exp["overlay"])
                report_images["Grad-CAM++ overlay"]=_png(exp["overlay_plus"])
        try:
            from src.disease_report import build_reports
            exam["pdf"],exam["docx"]=build_reports(exam=report_exam,evaluation=evaluation,knowledge=knowledge,sections=download_sections,findings=download_findings,images=report_images,graph_explanations=exam.get("graph_explanations"))
            exam["report_signature"]=signature; exam["errors"].pop("report",None)
        except Exception as exc:
            log_optional_error("PDF and Word report generation",exc)
            exam["pdf"]=None; exam["docx"]=None; exam["errors"]["report"]="Report generation failed."
    export={"examination_id":exam.get("examination_id"),"timestamp_utc":result.get("timestamp_utc"),"filename":exam.get("filename"),"image_sha256":result.get("image_sha256"),"selected_candidate":_model_label(result.get("model_name","")),"predicted_code":result.get("predicted_code"),"predicted_name":_disease(result.get("predicted_code")),"model_score":result.get("probability"),"uncertain":result.get("uncertain"),"uncertainty_details":result.get("uncertainty_details"),"calibration_status":result.get("calibration_status"),"probabilities":{code:{"name":_disease(code),"score":result.get("probabilities",{}).get(code)} for code in CLASS_CODES},"quality":quality,"morphology":seg.get("descriptors") if seg and seg.get("ok") else None,"abcde":abcde,"color_texture":{k:v for k,v in (feat or {}).items() if not isinstance(v,np.ndarray)},"patient_reported_history":report_exam.get("patient_history",{}) if include_history else None,"history_included_with_consent":bool(include_history),"report_sections":download_sections,"validated_findings":download_findings,"report_validation_errors":validation_errors,"errors":{key:"Internal error details withheld." for key in exam.get("errors",{})}}
    csv=pd.DataFrame([{"code":code.upper(),"disease":_disease(code),"model_score":result["probabilities"][code]} for code in CLASS_CODES]).to_csv(index=False)
    pdf_col,docx_col=st.columns(2,gap="medium")
    if exam.get("pdf"): pdf_col.download_button("Download professional PDF report",exam["pdf"],"dermascan_research_report.pdf","application/pdf",key="v5_pdf_download")
    else: pdf_col.caption("PDF report unavailable: " + exam.get("errors",{}).get("report","report generation pending"))
    if exam.get("docx"): docx_col.download_button("Download Microsoft Word report",exam["docx"],"dermascan_research_report.docx","application/vnd.openxmlformats-officedocument.wordprocessingml.document",key="v5_docx_download")
    else: docx_col.caption("Word report unavailable: " + exam.get("errors",{}).get("report","report generation pending"))
    d1,d2,d3=st.columns(3)
    with d1: st.download_button("Download seven-class CSV",csv,"dermascan_probabilities.csv","text/csv",key="v4_csv_v41",use_container_width=True)
    with d2: st.download_button("Download result JSON",json.dumps(export,indent=2,default=str),"dermascan_result.json","application/json",key="v4_json_v41",use_container_width=True)
    xlsx_bytes=None
    if figures.get("current_scores"):
        try:
            output=BytesIO()
            with pd.ExcelWriter(output,engine="openpyxl") as writer:
                pd.DataFrame([{"Code":c.upper(),"Disease":_disease(c),"Model score":float(result["probabilities"][c])} for c in CLASS_CODES]).to_excel(writer,sheet_name="Class scores",index=False)
                if evaluation.get("available"):
                    pd.DataFrame(evaluation["classification_report"]).T.to_excel(writer,sheet_name="Held-out metrics")
                    pd.DataFrame(evaluation["confusion_matrix"],index=evaluation["names"],columns=evaluation["names"]).to_excel(writer,sheet_name="Confusion matrix")
                if include_history and exam.get("patient_history"):
                    pd.DataFrame([exam["patient_history"]]).T.rename(columns={0:"Patient-reported value"}).to_excel(writer,sheet_name="Patient history")
            xlsx_bytes=output.getvalue()
        except Exception as exc:
            log_optional_error("Excel workbook generation",exc)
            xlsx_bytes=None; st.caption("Excel export unavailable.")
        if xlsx_bytes:
            st.download_button("Download Excel workbook",xlsx_bytes,"dermascan_research_data.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="v7_xlsx_download",use_container_width=True)
    with d3:
        stream=BytesIO(); Image.fromarray(rgb).save(stream,format="PNG")
        if include_images:
            st.download_button("Download original image PNG",stream.getvalue(),"dermascan_original.png","image/png",key="v4_png_v41",use_container_width=True)
        else:
            st.caption("Original image download is available when image consent is selected.")
    zip_signature=sha256(json.dumps({"export":export,"graph_keys":sorted(figures),"image_consent":include_images,"history_consent":include_history,"dataset_consent":include_dataset_record,"report_signature":signature},sort_keys=True,default=str).encode("utf-8")).hexdigest()
    if st.button("Prepare complete ZIP export",key="v7_prepare_zip",use_container_width=True):
        try:
            # Interactive graph export is intentionally generated only on request.
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            graph_files={}
            graph_data_rows=[]
            for key,figure in figures.items():
                if hasattr(figure,"to_html"):
                    graph_files[f"graphs/{key}.html"]=figure.to_html(full_html=True,include_plotlyjs=True).encode("utf-8")
                    for trace_index,trace in enumerate(figure.to_dict().get("data",[])):
                        def _as_list(value):
                            return value.tolist() if hasattr(value,"tolist") else value
                        xs=_as_list(trace.get("x")); ys=_as_list(trace.get("y")); labels=_as_list(trace.get("labels")); vals=_as_list(trace.get("values")); zs=_as_list(trace.get("z"))
                        if isinstance(labels,(list,tuple)) and isinstance(vals,(list,tuple)):
                            for label,value in zip(labels,vals): graph_data_rows.append({"graph":key,"series":trace.get("name") or trace.get("type"),"x":label,"y":value,"z":None})
                        elif isinstance(xs,(list,tuple)) or isinstance(ys,(list,tuple)):
                            xlist=xs if isinstance(xs,(list,tuple)) else [] ; ylist=ys if isinstance(ys,(list,tuple)) else []
                            for index in range(max(len(xlist),len(ylist))): graph_data_rows.append({"graph":key,"series":trace.get("name") or trace.get("type"),"x":xlist[index] if index<len(xlist) else None,"y":ylist[index] if index<len(ylist) else None,"z":None})
                        elif isinstance(zs,(list,tuple)):
                            for row_index,row_values in enumerate(zs if isinstance(zs,(list,tuple)) else []):
                                for col_index,value in enumerate(row_values if isinstance(row_values,(list,tuple)) else []): graph_data_rows.append({"graph":key,"series":trace.get("name") or trace.get("type"),"x":col_index,"y":row_index,"z":value})
            score_fig,score_ax=plt.subplots(figsize=(9,4.5))
            score_ax.barh([_disease(c) for c in CLASS_CODES][::-1],[result["probabilities"][c] for c in CLASS_CODES][::-1],color="#0D9488")
            score_ax.set_xlim(0,1); score_ax.set_xlabel("Model score"); score_ax.set_title("Current image · seven class model scores"); score_fig.tight_layout()
            png=BytesIO(); score_fig.savefig(png,format="png",dpi=140); plt.close(score_fig); graph_files["graphs/current_class_scores.png"]=png.getvalue()
            if evaluation.get("available"):
                cm_fig,cm_ax=plt.subplots(figsize=(7,6)); cm_ax.imshow(evaluation["confusion_matrix"],cmap="Blues"); cm_ax.set_title("Saved held-out confusion matrix"); cm_ax.set_xlabel("Predicted category"); cm_ax.set_ylabel("True category"); cm_fig.tight_layout()
                png=BytesIO(); cm_fig.savefig(png,format="png",dpi=140); plt.close(cm_fig); graph_files["graphs/heldout_confusion_matrix.png"]=png.getvalue()
            archive=BytesIO()
            with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr("result.json",json.dumps(export,indent=2,default=str))
                bundle.writestr("probabilities.csv",csv)
                bundle.writestr("graphs/graph_source_data.csv",pd.DataFrame(graph_data_rows,columns=["graph","series","x","y","z"]).to_csv(index=False))
                bundle.writestr("README.txt","DermaScan AI research files. Outputs are not diagnoses. Patient history and images are included only with separate consent. Graphs are generated from the current analysis or saved evaluation data.\n")
                if exam.get("pdf"): bundle.writestr("research_report.pdf",exam["pdf"])
                if exam.get("docx"): bundle.writestr("research_report.docx",exam["docx"])
                if xlsx_bytes: bundle.writestr("research_data.xlsx",xlsx_bytes)
                for name,content in graph_files.items(): bundle.writestr(name,content)
                if include_images:
                    bundle.writestr("images/original.png",stream.getvalue())
                    if seg.get("ok"):
                        overlay=BytesIO(); Image.fromarray(np.uint8(np.clip(seg["overlay_full"],0,255))).save(overlay,format="PNG"); bundle.writestr("images/segmentation_overlay.png",overlay.getvalue())
                    if exp:
                        for name,array in (("gradcam_overlay.png",exp.get("overlay")),("gradcam_plus_overlay.png",exp.get("overlay_plus"))):
                            if array is not None:
                                overlay=BytesIO(); Image.fromarray(np.uint8(np.clip(array,0,255))).save(overlay,format="PNG"); bundle.writestr("images/"+name,overlay.getvalue())
            exam["zip_export"]=archive.getvalue(); exam["zip_export_signature"]=zip_signature; exam["errors"].pop("zip_export",None)
        except Exception as exc:
            log_optional_error("ZIP export",exc)
            exam["zip_export"]=None; exam["errors"]["zip_export"]="Export unavailable."
    if exam.get("zip_export") and exam.get("zip_export_signature")==zip_signature:
        st.download_button("Download complete ZIP export",exam["zip_export"],"dermascan_complete_export.zip","application/zip",key="v7_zip_download",use_container_width=True)
    else:
        st.caption("Prepare the ZIP only when needed; interactive graph files are generated on request. " + exam.get("errors",{}).get("zip_export",""))

