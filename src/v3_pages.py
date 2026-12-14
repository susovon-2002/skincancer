"""V3 research workflow, local case management, and expanded image workspaces."""
from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from html import escape
from io import BytesIO
import json
import uuid

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.safe_render import safe_dataframe, safe_plotly_chart
from PIL import Image

from src.case_management import (add_review, cases_older_than, delete_case, export_case, get_case, list_cases,
                                 save_examination)
from src.config import CLASS_CODES, CLASS_NAMES, RESULTS
from src.image_analysis import (abcde_descriptors, color_texture_features, decode_image,
    dermoscopy_transform, image_quality_metrics, segment_lesion)
from src.localization import LANGUAGES, label
from src.research_report_v3 import build_case_report
from src.settings_manager import load_settings
from src.ui_pages import _agreement_for, _header, _infer_bytes, _normalize_upload_result, _upload_picker, display_model_label, model_options, selected_model

BODY_LOCATIONS = ["Head and face", "Scalp", "Neck", "Chest", "Back", "Abdomen", "Arms", "Hands", "Legs", "Feet", "Other", "Unspecified"]
AGE_RANGES = ["Not provided", "Prefer not to answer", "Unknown", "Under 18", "18–29", "30–44", "45–59", "60–74", "75 or older"]
SEX_OPTIONS = ["Not provided", "Prefer not to answer", "Unknown", "Female", "Male", "Intersex", "Self-described"]
SYMPTOM_OPTIONS = ["Reported size change", "Reported color change", "Reported shape change", "Itching", "Pain", "Bleeding", "Crusting", "Ulceration", "Non-healing", "Previous skin cancer", "Family history", "Reported sun exposure", "Previously examined by dermatologist"]


def _session_case():
    if "v3_case_id" not in st.session_state:
        st.session_state.v3_case_id = f"R-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"
        st.session_state.v3_lesions = [{"lesion_id": f"L-{uuid.uuid4().hex[:8].upper()}", "location": "Unspecified", "notes": ""}]
        st.session_state.v3_active_lesion = 0
        st.session_state.v3_history = {}


def _reset_session_case():
    st.session_state.v3_case_id = f"R-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"
    st.session_state.v3_lesions = [{"lesion_id":f"L-{uuid.uuid4().hex[:8].upper()}","location":"Unspecified","notes":""}]
    st.session_state.v3_active_lesion = 0
    st.session_state.v3_current_result = None
    st.session_state.v3_saved_exam_id = None


def _history_form(prefix="v3"):
    st.caption("Optional self-reported context. These answers are not sent to the image classifier and do not modify model scores.")
    cols=st.columns(2)
    age=cols[0].selectbox("Age range",AGE_RANGES,key=f"{prefix}_age")
    sex=cols[1].selectbox("Sex (voluntary)",SEX_OPTIONS,key=f"{prefix}_sex")
    duration=st.selectbox("Approximate lesion duration",["Not provided","Prefer not to answer","Unknown","Under 1 month","1–6 months","6–12 months","Over 1 year"],key=f"{prefix}_duration")
    symptoms=st.multiselect("Reported changes or history",SYMPTOM_OPTIONS,key=f"{prefix}_symptoms")
    notes=st.text_area("Additional patient-reported notes (avoid names, addresses, or contact details)",max_chars=2000,key=f"{prefix}_notes")
    return {"age_range":age,"sex":sex,"approximate_duration":duration,"reported_symptoms":symptoms,"additional_notes":notes}


def _current_result():
    result=st.session_state.get("v3_current_result")
    if not result: st.info("Run a research examination first. Results remain in this browser session unless you explicitly save them.")
    return result


def _consensus_statistics(consensus: dict) -> dict:
    rows=consensus.get("rows",[])
    if not rows:return {}
    matrix=np.asarray([[float(row.get("probabilities",{}).get(c,0.0)) for c in CLASS_CODES] for row in rows],dtype=float)
    matrix=np.clip(matrix,1e-12,1); matrix/=matrix.sum(axis=1,keepdims=True)
    mean=matrix.mean(axis=0); mean/=mean.sum()
    mixture=np.broadcast_to(mean,matrix.shape)
    js=float(np.mean(np.sum(matrix*np.log(matrix/mixture),axis=1)))
    ordered=np.sort(mean); pred=[row["predicted_code"] for row in rows]
    counts=pd.Series(pred).value_counts()
    pair_js=[]; pair_tv=[]; pair_top=[]
    for i in range(len(matrix)):
        for j in range(i+1,len(matrix)):
            midpoint=(matrix[i]+matrix[j])/2
            pair_js.append(float(.5*np.sum(matrix[i]*np.log(matrix[i]/midpoint))+.5*np.sum(matrix[j]*np.log(matrix[j]/midpoint))))
            pair_tv.append(float(.5*np.abs(matrix[i]-matrix[j]).sum()))
            pair_top.append(pred[i]!=pred[j])
    return {"top_class_share":float(counts.iloc[0]/len(rows)),"model_entropy_nats":float(-(mean*np.log(mean)).sum()),
            "mean_top_two_margin":float(ordered[-1]-ordered[-2]),"mean_js_divergence_nats":js,
            "mean_probability":{c:float(mean[i]) for i,c in enumerate(CLASS_CODES)},
            "top_class_agreement":int(counts.iloc[0]),"model_count":len(rows),
            "pairwise_js_divergence":float(np.mean(pair_js)) if pair_js else 0.0,
            "pairwise_total_variation":float(np.mean(pair_tv)) if pair_tv else 0.0,
            "pairwise_top_class_disagreement":float(np.mean(pair_top)) if pair_top else 0.0}


def _report_bytes(case_id, lesion, history, result, quality=None, morphology=None, color_texture=None, consensus=None, review=None, data=None, image_consent=False, heat=None):
    language=load_settings().get("language","English")
    return build_case_report(case_id,lesion["lesion_id"],lesion["location"],history,result,quality,morphology,color_texture,consensus,review,data,image_consent,heat,language)


def new_research_examination():
    _session_case(); language=load_settings().get("language","English")
    _header(label(language,"examination"),"Guided, optional workflow. All analysis is local; storage requires explicit consent.")
    st.info(label(language,"disclaimer"))
    id_cols=st.columns([3,1]); id_cols[0].text_input("Anonymous research case ID",key="v3_case_id",disabled=True,help="Generated locally. No personal name, address, phone, or other direct identifier.")
    id_cols[1].button("Start new case",key="v3_new_case",on_click=_reset_session_case)
    history=_history_form(); st.session_state.v3_history=history
    st.subheader("Lesion location record")
    lesions=st.session_state.v3_lesions
    active=st.selectbox("Lesion in this case",range(len(lesions)),format_func=lambda i:f"{lesions[i]['lesion_id']} · {lesions[i]['location']}",key="v3_lesion_index")
    st.session_state.v3_active_lesion=active; lesion=lesions[active]
    lesion["location"]=st.selectbox("Reported anatomical location",BODY_LOCATIONS,index=BODY_LOCATIONS.index(lesion["location"]) if lesion["location"] in BODY_LOCATIONS else 0,key="v3_location")
    lesion["notes"]=st.text_input("Optional lesion label or location notes",value=lesion.get("notes",""),max_chars=160,key="v3_lesion_notes")
    if st.button("Add another lesion to this case",key="v3_add_lesion"):
        lesions.append({"lesion_id":f"L-{uuid.uuid4().hex[:8].upper()}","location":"Unspecified","notes":""})
        st.session_state.v3_lesions=lesions; st.rerun()
    st.caption("Location is user-reported. The app does not infer anatomy from pixels.")
    uploaded=_upload_picker("Choose dermoscopic image (JPG, PNG, WebP)","v3_exam_upload")
    if not uploaded:
        st.caption("You can skip the image step and enter history or location only; no case is stored unless consent is given.")
        return
    data=uploaded.getvalue()
    try: rgb,meta=decode_image(data)
    except ValueError as exc: st.error(str(exc)); return
    q=image_quality_metrics(rgb)
    st.image(rgb,caption=f"Original image · {meta['width']}×{meta['height']} px",use_container_width=True)
    safe_dataframe(pd.DataFrame([{"quality indicator":k.replace("_"," "),"value":v} for k,v in q.items() if isinstance(v,(int,float,str))]),hide_index=True,use_container_width=True)
    st.caption("Quality flags are technical heuristics; they cannot establish image suitability.")
    analyze=st.button("Run existing production inference",type="primary",key="v3_run_inference")
    if analyze:
        try:
            with st.spinner("Running the selected research candidate locally…"):
                result=_infer_bytes(data,uploaded.name,"Automatic best available")
            st.session_state.v3_current_result=result; st.session_state.v3_image_bytes=data
            st.session_state.v3_quality=q; st.session_state.v3_morphology=None; st.session_state.v3_color_texture=None
            st.success("Inference completed. History answers did not enter the classifier.")
        except Exception as exc: st.error(f"Inference could not complete: {exc}")
    result=st.session_state.get("v3_current_result")
    if not result or result.get("image_sha256")!=sha256(data).hexdigest(): return
    st.subheader("Research result")
    cols=st.columns(4); cols[0].metric("Primary model output",f"{result['predicted_code'].upper()} · {result['predicted_name']}"); cols[1].metric("Top model score",f"{result['probability']:.1%}"); cols[2].metric("Inference",f"{result['elapsed_seconds']:.2f} s"); cols[3].metric("Uncertainty", "Review suggested" if result["uncertain"] else "No configured flag")
    st.info("Changing, bleeding, non-healing, symptomatic, or otherwise concerning lesions should be assessed by a qualified professional. A benign model label does not rule out skin cancer.")
    probs=pd.DataFrame([{"Category":CLASS_NAMES[c],"Code":c.upper(),"Model score":result["probabilities"][c]} for c in CLASS_CODES])
    safe_plotly_chart(px.bar(probs.sort_values("Model score"),x="Model score",y="Category",orientation="h",range_x=[0,1]),use_container_width=True)
    st.write(f"Selected research model: {display_model_label(result.get('model_name',''))} · {result.get('calibration_status','Unavailable')}")
    top=result.get("top_three",[])
    if top:
        st.markdown("**Ranked alternatives (model output, not clinician differential):** " + " · ".join(f"{x['name']} ({x['probability']:.1%})" for x in top))
        from src.educational_content import DIFFERENTIAL_CONTEXT
        for item in top:
            with st.expander(f"{item['name']} · general education"):
                st.write(DIFFERENTIAL_CONTEXT.get(item["code"],"General educational information unavailable."))
                st.caption("These are general category descriptions, not findings observed in this image.")
    with st.expander("Optional experimental morphology, color, and texture"):
        run_features=st.checkbox("Calculate descriptors for this image",key="v3_features_on")
        if run_features and st.button("Run optional image descriptors",key="v3_features_run"):
            seg=segment_lesion(rgb,"Otsu")
            st.session_state.v3_morphology=seg
            st.session_state.v3_color_texture=color_texture_features(rgb,seg.get("mask_full") if seg.get("ok") else None)
        seg=st.session_state.get("v3_morphology"); ct=st.session_state.get("v3_color_texture")
        if seg:
            if seg.get("ok"):
                st.image(seg["overlay_full"],caption="Experimental contour and hull overlay",use_container_width=True)
                safe_dataframe(pd.DataFrame([{"experimental measurement":k.replace("_"," "),"value":v} for k,v in seg["descriptors"].items()]),hide_index=True)
                safe_dataframe(pd.DataFrame([{ "feature":k,"value":v } for k,v in seg["descriptors"].items() if "diameter" in k or "area" in k or "axis" in k or "circularity" in k or "solidity" in k]),hide_index=True)
            else: st.info("Segmentation measurements unavailable: "+seg.get("reason","No stable mask."))
        if ct:
            st.write("Color and texture are mathematical descriptors, not confirmed dermoscopic structures.")
            st.write({k:v for k,v in ct.items() if k in {"rgb_mean","rgb_std","dominant_palette","color_entropy","texture","shannon_entropy_gray","lesion_background_mean_rgb_distance"}})
            st.image(ct["hog_visualization"],caption="HOG visualization",use_container_width=True)
    with st.expander("Optional sequential model consensus"):
        options=list(model_options())
        chosen=st.multiselect("Choose research candidates to compare (runs sequentially)",options,default=[x for x in [selected_model().get("name"),"mobilenetv3","xgboost_deep"] if x in options],format_func=display_model_label,key="v3_consensus_models")
        if st.button("Compare selected candidates",key="v3_consensus_run"):
            st.session_state.v3_consensus=_agreement_for(data,uploaded.name,chosen,result["image_sha256"])
        cons=st.session_state.get("v3_consensus")
        if cons and cons.get("rows"):
            stats=_consensus_statistics(cons); m=st.columns(6)
            m[0].metric("Top class agreement",f"{stats['top_class_agreement']} / {stats['model_count']}")
            m[1].metric("Mean-distribution margin",f"{stats['mean_top_two_margin']:.3f}")
            m[2].metric("Mean-distribution entropy",f"{stats['model_entropy_nats']:.3f} nats")
            m[3].metric("Model-to-mean JSD",f"{stats['mean_js_divergence_nats']:.4f} nats")
            m[4].metric("Pairwise top disagreement",f"{stats['pairwise_top_class_disagreement']:.1%}")
            m[5].metric("Pairwise total variation",f"{stats['pairwise_total_variation']:.3f}")
            safe_dataframe(pd.DataFrame([{k:v for k,v in row.items() if k!="probabilities"}|{f"p_{c}":row["probabilities"][c] for c in CLASS_CODES} for row in cons["rows"]]),hide_index=True,use_container_width=True)
            safe_plotly_chart(px.bar(pd.DataFrame([{"class":c,"mean score":p} for c,p in stats["mean_probability"].items()]),x="class",y="mean score",range_y=[0,1],title="Average across selected candidates"),use_container_width=True)
            st.caption("Scores across related candidates may be correlated; the average is descriptive and not a separately calibrated output.")
    consent=st.checkbox("I consent to store this anonymous case history and research result locally.",value=False,key="v3_save_consent")
    image_consent=st.checkbox("Separately consent to storing the uploaded image in the local case folder.",value=False,key="v3_image_storage_consent")
    if st.button("Save examination with consent",key="v3_save_exam",disabled=not consent):
        try:
            exam_id=save_examination(st.session_state.v3_case_id,lesion["lesion_id"],lesion["location"],history,
            {**result,"examination_id":str(uuid.uuid4()),"quality":q,"morphology":_json_safe(st.session_state.get("v3_morphology")),
                 "color_texture_summary":_json_safe(st.session_state.get("v3_color_texture"))},result["image_sha256"],
                consent=consent,image_bytes=data if image_consent else None,image_storage_consent=image_consent,
                lesion_notes=lesion.get("notes",""))
            st.session_state.v3_saved_exam_id=exam_id; st.success(f"Saved locally. Examination ID: {exam_id}")
        except Exception as exc: st.error(f"Could not save examination: {exc}")
    case_id=st.session_state.v3_case_id
    heat=st.session_state.get("v3_heatmap_png")
    include_pdf_image=st.checkbox("Include original image in downloaded PDF (separate consent; not retained by default)",value=False,key="v3_pdf_image_consent")
    report_parts={"case_id":case_id,"lesion":lesion,"history":history,"image_sha":result["image_sha256"],
                  "features":bool(st.session_state.get("v3_morphology")),"language":language,"image_consent":include_pdf_image,
                  "consensus":bool(st.session_state.get("v3_consensus"))}
    report_key=sha256(json.dumps(report_parts,sort_keys=True,default=str).encode()).hexdigest()
    if st.session_state.get("v3_pdf_key")!=report_key:
        st.session_state.v3_pdf_key=report_key; st.session_state.v3_pdf=None
    if st.button("Generate multipage PDF research report",key="v3_pdf_generate"):
        try:
            st.session_state.v3_pdf=build_case_report(case_id,lesion["lesion_id"],lesion["location"],history,
                {**result,"examination_id":st.session_state.get("v3_saved_exam_id","Session-only")},q,
                st.session_state.get("v3_morphology"),st.session_state.get("v3_color_texture"),
                st.session_state.get("v3_consensus"),None,data if include_pdf_image else None,
                include_pdf_image,heat,language)
            st.session_state.v3_pdf_key=report_key
        except Exception as exc: st.error(f"PDF generation failed: {exc}")
    pdf=st.session_state.get("v3_pdf")
    if pdf: st.download_button("Download multipage PDF research report",pdf,"dermascan_v3_research_report.pdf","application/pdf",key="v3_pdf_download")
    st.download_button("Download examination JSON",json.dumps({"case_id":case_id,"lesion":lesion,"history":history,"result":result,"quality":q},indent=2,default=str),"dermascan_v3_examination.json","application/json",key="v3_json_download")
    st.download_button("Download seven-class probabilities CSV",pd.DataFrame([{"class":k,"score":v} for k,v in result["probabilities"].items()]).to_csv(index=False),"dermascan_v3_probabilities.csv","text/csv",key="v3_csv_download")
    feature_values={k:v for k,v in (st.session_state.get("v3_morphology") or {}).get("descriptors",{}).items()}
    if feature_values: st.download_button("Download morphology measurements CSV",pd.DataFrame([{"feature":k,"value":v} for k,v in feature_values.items()]).to_csv(index=False),"dermascan_v3_morphology.csv","text/csv")
    html=("<!doctype html><meta charset='utf-8'><title>DermaScan V3 research summary</title><h1>DermaScan AI V3.0 Pro</h1>"
          f"<p>Case {escape(case_id)} · Lesion {escape(lesion['lesion_id'])} · Reported location {escape(lesion['location'])}</p>"
          f"<h2>Model output</h2><p>{escape(result['predicted_name'])} · {float(result['probability']):.1%} model score · uncertainty flagged: {bool(result['uncertain'])}</p>"
          "<p>Research output only. This is not a diagnosis or individual disease probability.</p>")
    st.download_button("Download HTML research summary",html,"dermascan_v3_summary.html","text/html")
    try:
        import openpyxl  # noqa: F401
        workbook=BytesIO()
        with pd.ExcelWriter(workbook,engine="openpyxl") as writer:
            pd.DataFrame([{"class":k,"score":v} for k,v in result["probabilities"].items()]).to_excel(writer,index=False,sheet_name="Probabilities")
            if feature_values: pd.DataFrame([{"feature":k,"value":v} for k,v in feature_values.items()]).to_excel(writer,index=False,sheet_name="Morphology")
        st.download_button("Download Excel research workbook",workbook.getvalue(),"dermascan_v3_research.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except ImportError: st.caption("Excel export is unavailable because openpyxl is not installed; PDF, HTML, JSON, and CSV remain available.")
    st.caption("Predictions and reported symptoms are kept separate. No symptoms are used to alter model output.")


def _json_safe(value):
    if value is None: return None
    if isinstance(value,dict): return {k:_json_safe(v) for k,v in value.items() if not isinstance(v,np.ndarray)}
    if isinstance(value,(list,tuple)): return [_json_safe(v) for v in value]
    if isinstance(value,np.ndarray): return None
    if isinstance(value,(np.integer,np.floating)): return value.item()
    return value


def patient_reported_history():
    _session_case(); language=load_settings().get("language","English")
    _header(label(language,"history"),"Optional reported context, isolated from all image-model inputs.")
    st.text_input("Anonymous case ID",key="v3_case_id")
    st.session_state.v3_history=_history_form("v3_history_page")
    st.info("These are patient-reported data, not image-derived features. They are session-only until an explicit consented save in New Research Examination.")


def anatomical_mapping():
    _session_case(); _header("Anatomical Lesion Mapping","Record the user-reported location of one or more lesions under an anonymous case.")
    st.caption(f"Case: {st.session_state.v3_case_id}. Location is not inferred from an image.")
    for i,lesion in enumerate(st.session_state.v3_lesions):
        with st.expander(f"{lesion['lesion_id']} · {lesion['location']}",expanded=i==st.session_state.v3_active_lesion):
            lesion["location"]=st.selectbox("Region",BODY_LOCATIONS,index=BODY_LOCATIONS.index(lesion["location"]) if lesion["location"] in BODY_LOCATIONS else 0,key=f"maploc_{i}")
            lesion["notes"]=st.text_input("Optional note",lesion.get("notes",""),key=f"mapnote_{i}")
    if st.button("Add lesion location",key="map_add"):
        st.session_state.v3_lesions.append({"lesion_id":f"L-{uuid.uuid4().hex[:8].upper()}","location":"Unspecified","notes":""}); st.rerun()
    st.info("The diagram is represented by local selection controls. No anatomical image or external service is used.")


def digital_dermoscopy_studio():
    _header("Digital Dermoscopy Studio","Display-only image adjustments and a mathematical intensity visualization. Adjusted pixels are never sent to the classifier.")
    upload=_upload_picker("Choose an image for the display studio","v3_studio_upload")
    if not upload: return
    data=upload.getvalue()
    try: rgb,meta=decode_image(data)
    except ValueError as exc: st.error(str(exc)); return
    st.caption(f"Immutable original · {meta['width']}×{meta['height']} · {meta['format']}")
    controls=st.columns(4)
    view=controls[0].selectbox("View",["Original","Grayscale","Red channel","Green channel","Blue channel","HSV hue","HSV saturation","HSV value","LAB lightness","LAB a","LAB b","Color inverted"],key="v3_studio_view")
    brightness=controls[1].slider("Brightness",-80,80,0,key="v3_studio_brightness")
    contrast=controls[2].slider("Contrast",0.5,2.0,1.0,0.05,key="v3_studio_contrast")
    gamma=controls[3].slider("Gamma",0.4,2.5,1.0,0.05,key="v3_studio_gamma")
    c1,c2,c3=st.columns(3)
    clahe=c1.checkbox("Apply CLAHE display enhancement",key="v3_clahe")
    equalize=c2.checkbox("Apply luminance histogram equalization",key="v3_equalize",disabled=clahe)
    hair=c3.checkbox("Preview heuristic hair-artifact inpainting",key="v3_hair")
    sharpen=st.slider("Sharpening preview",0.0,1.5,0.0,0.1,key="v3_sharpen")
    transformed=dermoscopy_transform(rgb,brightness=brightness,contrast=contrast,gamma=gamma,view=view,clahe=clahe,sharpen=sharpen,remove_hair=hair,histogram_equalization=equalize)
    left,right=st.columns(2); left.image(rgb,caption="Original (unchanged)",use_container_width=True); right.image(transformed,caption=f"Display only · {view}",use_container_width=True)
    st.caption("For production inference, upload the original separately. Hair removal, CLAHE, and display adjustments are not the trained model preprocessing.")
    x0=st.slider("ROI left",0,max(0,meta['width']-32),0,key="v3_roi_x"); y0=st.slider("ROI top",0,max(0,meta['height']-32),0,key="v3_roi_y")
    rw=st.slider("ROI width",32,meta['width']-x0,meta['width']-x0,key="v3_roi_w"); rh=st.slider("ROI height",32,meta['height']-y0,meta['height']-y0,key="v3_roi_h")
    st.image(rgb[y0:y0+rh,x0:x0+rw],caption="ROI preview only",use_container_width=True)
    try:
        import cv2
        rows=[]
        for channel,name in enumerate(("Red","Green","Blue")):
            hist,edges=np.histogram(rgb[:,:,channel],bins=32,range=(0,256))
            rows.extend({"intensity bin":float(edges[i]),"pixels":int(hist[i]),"channel":name} for i in range(len(hist)))
        safe_plotly_chart(px.bar(pd.DataFrame(rows),x="intensity bin",y="pixels",color="channel",barmode="overlay",title="Original RGB intensity histograms"),use_container_width=True)
        surf_kind=st.selectbox("Mathematical surface view",["Grayscale intensity","Mean RGB intensity","HSV hue","Local edge strength"],key="v3_surface_kind")
        resolution=st.slider("Surface resolution",32,96,64,8,key="v3_surface_resolution")
        palette=st.selectbox("Surface color scale",["Viridis","Cividis","Plasma","Inferno"],key="v3_surface_palette")
        small=Image.fromarray(rgb).resize((resolution,resolution)); sample=np.asarray(small,dtype=np.uint8)
        gray=np.asarray(small.convert("L"),dtype=np.float32)
        if surf_kind=="HSV hue": z=cv2.cvtColor(sample,cv2.COLOR_RGB2HSV)[:,:,0].astype(np.float32)
        elif surf_kind=="Mean RGB intensity": z=sample.mean(axis=2).astype(np.float32)
        elif surf_kind=="Local edge strength": z=cv2.Laplacian(gray,cv2.CV_32F); z=np.abs(z)
        else: z=gray
        fig=go.Figure(data=[go.Surface(z=z,surfacecolor=z,colorscale=palette)]); fig.update_layout(title=f"3D surface of 2D {surf_kind.lower()} · not skin anatomy or depth",scene={"xaxis_title":"Image x","yaxis_title":"Image y","zaxis_title":"Intensity / feature"},height=500)
        safe_plotly_chart(fig,use_container_width=True)
        st.caption("Surface height encodes pixel intensity only. It does not measure thickness, tissue depth, or anatomy.")
    except Exception as exc: st.info(f"Optional visualization unavailable: {exc}")


def advanced_segmentation_lab():
    _header("Advanced Segmentation Laboratory","Optional classical masks; segmentation failure makes downstream measurements unavailable.")
    upload=_upload_picker("Choose an image for segmentation","v3_seg_upload")
    if not upload:return
    try: rgb,meta=decode_image(upload.getvalue())
    except ValueError as exc: st.error(str(exc)); return
    method=st.selectbox("Method",["Otsu","Adaptive","GrabCut","K-means color","Watershed"],key="v3_seg_method")
    morphology=st.selectbox("Morphological cleanup",["Open + close","Open","Close","None"],key="v3_seg_morph")
    iterations=st.slider("Cleanup iterations",0,4,2,key="v3_seg_iters")
    offset=st.slider("Otsu threshold adjustment",-40,40,0,key="v3_seg_offset",disabled=method not in {"Otsu","GrabCut"})
    if st.button("Create experimental mask",key="v3_seg_run"):
        seg=segment_lesion(rgb,method,use_grabcut=method=="GrabCut",morphology=morphology,iterations=iterations,threshold_offset=offset)
        st.session_state.v3_segmentation=seg
    seg=st.session_state.get("v3_segmentation")
    if not seg:return
    if not seg.get("ok"): st.warning("Measurements unavailable: "+seg.get("reason","Mask invalid.")); return
    cols=st.columns(3); cols[0].image(rgb,caption="Original"); cols[1].image(seg["mask_full"],caption="Mask"); cols[2].image(seg["overlay_full"],caption="Contour and hull")
    descriptors=seg["descriptors"]
    safe_dataframe(pd.DataFrame([{"measurement":k.replace("_"," "),"value":v,"unit":"pixels or dimensionless; no physical calibration"} for k,v in descriptors.items()]),hide_index=True,use_container_width=True)
    st.caption("Physical dimensions are unavailable unless the source image includes a reliable scale reference in the same plane.")
    with st.expander("Optional user-supplied scale calibration"):
        st.write("Enter a known reference length visible in this image. This arithmetic does not verify the reference, camera geometry, or image plane.")
        ref_px=st.number_input("Reference length in pixels",min_value=0.0,value=0.0,step=1.0,key="v3_ref_px")
        ref_mm=st.number_input("Reference length in millimeters",min_value=0.0,value=0.0,step=0.1,key="v3_ref_mm")
        lesion_px=descriptors.get("equivalent_diameter_pixels")
        if ref_px>0 and ref_mm>0 and lesion_px is not None:
            st.metric("Estimated equivalent diameter from supplied scale",f"{lesion_px*ref_mm/ref_px:.2f} mm")
            st.caption("User-calibrated estimate only; segmentation and scale placement errors are not assessed.")
    mask_buf=BytesIO(); Image.fromarray(seg["mask_full"]).save(mask_buf,format="PNG")
    overlay_buf=BytesIO(); Image.fromarray(seg["overlay_full"]).save(overlay_buf,format="PNG")
    dl1,dl2=st.columns(2); dl1.download_button("Download segmentation mask PNG",mask_buf.getvalue(),"dermascan_v3_mask.png","image/png"); dl2.download_button("Download contour overlay PNG",overlay_buf.getvalue(),"dermascan_v3_contour.png","image/png")
    if st.button("Calculate local color and texture features",key="v3_seg_features"):
        st.session_state.v3_seg_features=color_texture_features(rgb,seg["mask_full"])
    feat=st.session_state.get("v3_seg_features")
    if feat:
        st.write({k:v for k,v in feat.items() if k in {"dominant_palette","color_entropy","texture","shannon_entropy_gray","lesion_background_mean_rgb_distance"}})
        palette=feat["dominant_palette"]; swatches=np.zeros((60,80*len(palette),3),np.uint8)
        for i,item in enumerate(palette): swatches[:,i*80:(i+1)*80]=item["rgb"]
        st.image(swatches,caption="Dominant RGB palette; segment fractions are experimental",use_container_width=False)
        channel_space=st.selectbox("Color histogram space",["RGB","HSV","LAB"],key="v3_color_hist_space")
        hist_key={"RGB":"rgb_histograms","HSV":"hsv_histograms","LAB":"lab_histograms"}[channel_space]
        hist_rows=[]
        for i,name in enumerate(("Channel 1","Channel 2","Channel 3")):
            hist_rows.extend({"bin":b,"pixel count":n,"channel":name} for b,n in enumerate(feat[hist_key][i]))
        safe_plotly_chart(px.bar(pd.DataFrame(hist_rows),x="bin",y="pixel count",color="channel",barmode="overlay",title=f"{channel_space} color histograms"),use_container_width=True)
        cols=st.columns(4); cols[0].image(feat["color_cluster_map"],caption="K-means color regions"); cols[1].image(feat["hog_visualization"],caption="HOG"); cols[2].image(feat["sobel_visualization"],caption="Sobel edge strength"); cols[3].image(feat["canny_visualization"],caption="Canny edges")
        st.image(np.uint8(np.clip(np.abs(feat["laplacian_visualization"]),0,255)),caption="Absolute Laplacian response")
        st.download_button("Export feature table CSV",pd.DataFrame([{"feature":k,"value":json.dumps(v,default=str)} for k,v in feat.items() if not isinstance(v,np.ndarray)]).to_csv(index=False),"dermascan_v3_image_features.csv","text/csv")
    st.warning(seg.get("note","Experimental segmentation only."))


def differential_classification():
    _header("Differential Classification","Display model-ranked alternatives with general educational context. This is not a clinician's differential diagnosis.")
    result=_current_result()
    if not result:return
    from src.educational_content import DIFFERENTIAL_CONTEXT
    for item in result.get("top_three",[]):
        code=item["code"]
        st.subheader(f"{item['name']} · {item['probability']:.1%} model score")
        st.write(DIFFERENTIAL_CONTEXT.get(code,"General educational description unavailable."))
        st.caption("General category information. The model did not verify these characteristics in the uploaded image.")
        st.markdown("**What this image run measured:** " + str(st.session_state.get("v3_quality",{}).get("technical_status","Image measurements unavailable")))
        st.markdown("**Cannot determine from this image:** histopathology, stage, depth, metastasis, patient risk, or diagnosis.")
    from src.educational_content import EDUCATIONAL_REFERENCES
    codes={x["code"] for x in result.get("top_three",[])}
    source_by_code={"akiec":"AAD actinic keratosis overview","bcc":"AAD basal cell carcinoma","mel":"AAD melanoma symptoms"}
    sources=[name for code,name in source_by_code.items() if code in codes]
    if sources:
        st.markdown("**Educational sources:**")
        for name in sources: st.markdown(f"- [{name}]({EDUCATIONAL_REFERENCES[name]})")
    st.info("A model-ranked alternative is not a medical differential or diagnostic opinion.")


def longitudinal_comparison():
    _session_case(); _header("Longitudinal Lesion Comparison","Compare dated images of the same reported lesion. Differences can reflect acquisition conditions and do not establish progression.")
    uploads=_upload_picker("Upload at least two dated images of the same lesion","v3_longitudinal_upload",multiple=True)
    if len(uploads or [])<2: st.info("Select two or more images to compare."); return
    datecols=st.columns(min(3,len(uploads))); dated=[]
    for i,u in enumerate(uploads): dated.append((u,datecols[i%len(datecols)].date_input(f"Date · {u.name}",value=date.today(),key=f"v3_long_date_{i}")))
    run_models=st.checkbox("Optionally run existing model on each original image (sequentially)",key="v3_long_models")
    register=st.checkbox("Attempt optional affine image registration for pixel comparison",value=False,key="v3_long_register")
    if st.button("Compare dated images",key="v3_long_run"):
        import cv2
        records=[]
        for u,dt in dated:
            try:
                rgb,meta=decode_image(u.getvalue()); q=image_quality_metrics(rgb)
                row={"file":u.name,"date":dt,"image":rgb,"quality":q,"mean_rgb":rgb.mean(axis=(0,1)).tolist()}
                if run_models:
                    pred=_infer_bytes(u.getvalue(),u.name,"Automatic best available"); row["probabilities"]=pred["probabilities"]; row["predicted_code"]=pred["predicted_code"]
                records.append(row)
            except Exception as exc: st.error(f"{u.name}: {exc}")
        records.sort(key=lambda x:x["date"]); st.session_state.v3_long_records=records
        if len(records)>1:
            base=cv2.resize(records[0]["image"],(256,256)); base_gray=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.0
            diffs=[]
            for row in records[1:]:
                current=cv2.resize(row["image"],(256,256)); aligned=current; status="resized only"
                if register:
                    try:
                        warp=np.eye(2,3,dtype=np.float32); criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,1e-5)
                        _,warp=cv2.findTransformECC(base_gray,cv2.cvtColor(current,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.0,warp,cv2.MOTION_AFFINE,criteria)
                        aligned=cv2.warpAffine(current,warp,(256,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT); status="affine ECC attempted"
                    except cv2.error: status="registration failed; resized-only comparison"
                delta=np.abs(base.astype(float)-aligned.astype(float)); diffs.append(float(delta.mean()))
                row["difference_map"]=np.uint8(np.clip(delta.mean(axis=2)*4,0,255)); row["registration_status"]=status
            st.session_state.v3_long_pixel_differences=diffs
    records=st.session_state.get("v3_long_records",[])
    if records:
        cols=st.columns(min(4,len(records)))
        for col,row in zip(cols,records): col.image(row["image"],caption=f"{row['date']} · {row['file']}"); col.write(f"RGB mean: {np.round(row['mean_rgb'],1).tolist()}")
        safe_dataframe(pd.DataFrame([{k:v for k,v in row.items() if k not in {"image","quality","probabilities"}}|{"quality":row["quality"]["technical_status"],"prediction":row.get("predicted_code","Not run")} for row in records]),hide_index=True)
        if any("probabilities" in row for row in records):
            long=[]
            for row in records:
                for code,score in row.get("probabilities",{}).items(): long.append({"date":str(row["date"]),"category":code,"model score":score})
            if long: safe_plotly_chart(px.line(pd.DataFrame(long),x="date",y="model score",color="category",markers=True,title="Per-image model scores · not a progression estimate"),use_container_width=True)
        if len(records)>1 and "difference_map" in records[1]:
            st.subheader("Experimental difference maps")
            dcols=st.columns(min(4,len(records)-1))
            for col,row in zip(dcols,records[1:]): col.image(row["difference_map"],caption=f"Difference vs earliest · {row['registration_status']}")
        st.warning("Images were resized for a simple pixel-difference view; there is no registration guarantee. Lighting, magnification, camera angle, compression, and scale can drive apparent differences. This does not predict growth.")


def case_management():
    _header(label(load_settings().get("language","English"),"cases"),"Local SQLite case records. Only examinations saved with consent appear here.")
    query=st.text_input("Search anonymous case ID",key="v3_case_search")
    try: cases=list_cases(query)
    except Exception as exc: st.error(f"Case database unavailable: {exc}"); return
    if not cases: st.info("No consented research cases found."); return
    retention=int(load_settings().get("retention_days",0))
    if retention:
        old=cases_older_than(retention)
        st.caption(f"Retention preference: flag records older than {retention} days. No record is removed automatically.")
        if old:
            st.warning(f"{len(old)} case(s) are beyond the configured retention period.")
            purge=st.checkbox(f"Confirm deleting these {len(old)} local case records and any no-longer-referenced saved images",key="v3_retention_confirm")
            if st.button("Apply manual retention cleanup",disabled=not purge,key="v3_retention_apply"):
                for old_id in old:
                    for image in delete_case(old_id):
                        try: image.resolve().relative_to((RESULTS/"research_cases"/"images").resolve()); image.unlink(missing_ok=True)
                        except (ValueError,OSError): pass
                st.success("Configured retention cleanup completed."); st.rerun()
    safe_dataframe(pd.DataFrame(cases),hide_index=True,use_container_width=True)
    case_ids=[c["case_id"] for c in cases]
    selected=st.selectbox("Open case",case_ids,key="v3_case_select")
    case=get_case(selected)
    if case:
        st.write({k:case[k] for k in ("case_id","created_at","updated_at","history")})
        st.subheader("Lesions and examinations")
        for lesion in case["lesions"]:
            with st.expander(f"{lesion['lesion_id']} · {lesion['location']}"):
                st.write(lesion.get("notes",""))
                exams=[x for x in case["examinations"] if x["lesion_id"]==lesion["lesion_id"]]
                safe_dataframe(pd.DataFrame([{ "examination_id":e["examination_id"],"created_at":e["created_at"],"image_hash":e["image_sha256"],"image_stored":bool(e["image_path"]),"prediction":e["output"].get("predicted_code"),"model":display_model_label(e["output"].get("model_name",""))} for e in exams]),hide_index=True)
        st.subheader("Independent reviewer notes")
        exam_ids=[e["examination_id"] for e in case["examinations"]]
        if exam_ids:
            exam=st.selectbox("Examination to review",exam_ids,key="v3_review_exam")
            reviewer=st.text_input("Reviewer identifier (optional)",key="v3_review_name")
            obs=st.text_area("Independent observations",key="v3_review_obs")
            category=st.selectbox("Independent category",["Not provided","Prefer not to answer"]+[f"{c} · {CLASS_NAMES[c]}" for c in CLASS_CODES],key="v3_review_class")
            agreement=st.selectbox("Agreement with AI output",["Not assessed","Agree","Disagree","Partially agree"],key="v3_review_agree")
            verified=st.text_area("Optional reference to verified clinical findings",key="v3_review_verified")
            status=st.selectbox("Review status",["Draft","Completed","Follow-up required"],key="v3_review_status")
            if st.button("Save independent reviewer entry",key="v3_review_save"):
                add_review(exam,reviewer,obs,category,agreement,verified,status); st.success("Reviewer notes saved separately from model output.")
            if case["reviews"]: safe_dataframe(pd.DataFrame(case["reviews"]),hide_index=True,use_container_width=True)
    try:
        payload=export_case(selected)
        st.download_button("Export selected case JSON",json.dumps(payload,indent=2,default=str),f"{selected}.json","application/json")
        flat=[]
        for ex in payload["examinations"]:
            flat.append({"case_id":selected,"lesion_id":ex["lesion_id"],"examination_id":ex["examination_id"],"timestamp":ex["created_at"],**{f"p_{k}":v for k,v in ex["output"].get("probabilities",{}).items()}})
        st.download_button("Export case probability CSV",pd.DataFrame(flat).to_csv(index=False),f"{selected}_probabilities.csv","text/csv")
    except Exception as exc: st.info(f"Export unavailable: {exc}")
    st.subheader("Delete case")
    confirm=st.checkbox(f"Confirm permanent local deletion of case {selected} and its saved image files",key="v3_delete_confirm")
    if st.button("Delete selected case permanently",disabled=not confirm,key="v3_delete_case"):
        paths=delete_case(selected)
        for path in paths:
            try: path.resolve().relative_to((RESULTS/"research_cases"/"images").resolve()); path.unlink(missing_ok=True)
            except (ValueError,OSError): pass
        st.success("Case and linked records deleted."); st.rerun()


def reviewer_mode():
    _header(label(load_settings().get("language","English"),"review"),"Independent academic or clinician review, stored separately and never presented as model-verified care.")
    case_ids=[c["case_id"] for c in list_cases()]
    if not case_ids: st.info("Save a case with consent before adding reviewer notes."); return
    case=st.selectbox("Case",case_ids,key="review_page_case"); record=get_case(case)
    if not record or not record["examinations"]: st.info("This case has no examination to review."); return
    exam=st.selectbox("Examination",[x["examination_id"] for x in record["examinations"]],key="review_page_exam")
    st.write("AI output:",next(x["output"].get("predicted_code","Unavailable") for x in record["examinations"] if x["examination_id"]==exam))
    reviewer=st.text_input("Reviewer ID (optional)",key="review_page_name"); obs=st.text_area("Independent observations",key="review_page_obs")
    category=st.selectbox("Independent category",["Not provided"]+[f"{c} · {CLASS_NAMES[c]}" for c in CLASS_CODES],key="review_page_class")
    agreement=st.selectbox("Agreement",["Not assessed","Agree","Disagree","Partially agree"],key="review_page_agree")
    verified=st.text_area("Reference to verified findings (optional)",key="review_page_verified")
    if st.button("Save independent review",key="review_page_save"):
        add_review(exam,reviewer,obs,category,agreement,verified,"Draft"); st.success("Saved as independent reviewer input; no verification badge was added.")


def voice_report():
    _header("Offline Voice Report","Optional local speech; audio is not a clinician consultation.")
    try:
        import pyttsx3
    except ImportError:
        st.info("Offline voice is unavailable because pyttsx3 is not installed. The application will not download speech software or use an online voice service.")
        return
    result=_current_result()
    if not result:return
    summary=f"Research output: {result['predicted_name']}. Model score {result['probability']:.1%}. This is not a diagnosis. Please consult a qualified dermatologist for assessment."
    if st.button("Generate local speech",key="v3_tts"):
        try:
            engine=pyttsx3.init(); engine.save_to_file(summary,str(RESULTS/"upgrade_v3"/"research_summary.wav")); engine.runAndWait()
            st.audio((RESULTS/"upgrade_v3"/"research_summary.wav").read_bytes(),format="audio/wav")
            st.download_button("Download generated audio",(RESULTS/"upgrade_v3"/"research_summary.wav").read_bytes(),"dermascan_research_summary.wav","audio/wav")
        except Exception as exc: st.info(f"Local speech engine unavailable: {exc}")


def explanation_capabilities():
    """Display optional methods only when installed; never fake a computed explanation."""
    import importlib.util
    result=_current_result()
    if not result:return
    _header("Advanced Evidence and Explainability","Saved model explanation views are available when supported. Internal architecture details are withheld.")
    st.write("Existing Grad-CAM and Grad-CAM++ are available in the prediction result's Explainable AI tab.")
    if not importlib.util.find_spec("shap"):
        st.info("SHAP is unavailable because the optional package is not installed. No online API or fabricated SHAP values are used.")
    data=st.session_state.get("v3_image_bytes") or st.session_state.get("v2_last_bytes")
    if not data:
        st.info("Run a prediction in this session before requesting an explanation."); return
    method=st.selectbox("On-demand explanation method",["Integrated Gradients","Saliency map","Occlusion sensitivity"],key="v3_explain_method")
    model_names=[name for name,path in model_options(include_ensemble=False).items() if path.suffix==".keras"]
    if not model_names: st.info("No saved differentiable neural model is available."); return
    model_name=st.selectbox("Saved research model",model_names,index=model_names.index("cnn") if "cnn" in model_names else 0,format_func=display_model_label,key="v3_explain_model")
    result=st.session_state.get("v3_current_result") or st.session_state.get("v2_last_result") or {}
    code=st.selectbox("Target class score",CLASS_CODES,index=CLASS_CODES.index(result.get("predicted_code","nv")) if result.get("predicted_code") in CLASS_CODES else 0,key="v3_explain_target")
    if st.button("Generate selected explanation",key="v3_explain_run"):
        try:
            import tensorflow as tf
            from src.dl_models import load_model
            from src.explainability import integrated_gradients,saliency_map,occlusion_sensitivity
            path=model_options(include_ensemble=False)[model_name]; model=load_model(tf,path,compile=False)
            rgb,_=decode_image(data); size=(int(model.input_shape[1]),int(model.input_shape[2]))
            image=np.asarray(Image.fromarray(rgb).resize((size[1],size[0])),dtype=np.float32)
            fn={"Integrated Gradients":integrated_gradients,"Saliency map":saliency_map,"Occlusion sensitivity":occlusion_sensitivity}[method]
            heat=fn(model,image,CLASS_CODES.index(code)); st.session_state.v3_explanation={"heat":heat,"rgb":rgb,"method":method,"model":model_name,"class":code}
        except Exception: st.warning("This explanation is unavailable for the selected research model. Internal details are withheld.")
    exp=st.session_state.get("v3_explanation")
    if exp:
        import cv2
        opacity=st.slider("Overlay opacity",0.1,0.9,0.45,0.05,key="v3_explain_opacity")
        heat=cv2.resize(exp["heat"],(exp["rgb"].shape[1],exp["rgb"].shape[0])); cmap=cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1]
        overlay=np.uint8(np.clip(exp["rgb"]*(1-opacity)+cmap*opacity,0,255))
        c1,c2=st.columns(2); c1.image(exp["rgb"],caption="Original"); c2.image(overlay,caption=f"{exp['method']} · {exp['model']} · target {exp['class']}")
        st.caption("Attributions and occlusion effects are model explanations, not proof of a clinical feature or decision rationale.")
        buf=BytesIO(); Image.fromarray(overlay).save(buf,format="PNG"); st.download_button("Download explanation overlay",buf.getvalue(),"dermascan_v3_explanation.png","image/png",key="v3_explain_download")

