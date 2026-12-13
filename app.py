"""DermaScan AI V4.1 Pro research workstation; inference-only, no training on app startup."""
import streamlit as st

from src.ui_pages import (
    about_documentation, abcde_analysis, advanced_image_analysis, ai_image_prediction,
    application_settings, batch_classification, dataset_analytics,
    explainable_ai_studio, image_comparison,
    lesion_encyclopedia, model_agreement_analysis, model_performance,
    prediction_history, research_assistant, research_report_center,
    system_monitor,
)
from src.ui_pages import _ensure_session, registry
from src.v3_pages import (advanced_segmentation_lab, anatomical_mapping, case_management,
    differential_classification, digital_dermoscopy_studio, explanation_capabilities,
    longitudinal_comparison, new_research_examination, patient_reported_history,
    reviewer_mode, voice_report)
from src.localization import label
from src.v4_homepage import _model_label, v4_homepage

st.set_page_config(page_title="DermaScan AI V4.1 PRO", page_icon="🔬", layout="wide",
                   initial_sidebar_state="collapsed", menu_items={
                       "About": "DermaScan AI PRO · local medical image research application · not a diagnostic device"
                   })
_ensure_session()
settings=st.session_state.v2_settings
dark=settings.get("theme")=="Dark"
bg="#0C1824" if dark else "#F5F8FA"
surface="#142536" if dark else "#FFFFFF"
text="#EAF2F7" if dark else "#18324A"
muted="#A8BBC8" if dark else "#566579"
border="#294155" if dark else "#DCE6EC"
st.markdown(f"""
<style>
:root {{ --ds-navy:#081C2C; --ds-teal:#0D9488; --ds-aqua:#22D3EE; }}
.stApp {{ background:{bg}; color:{text}; }}
[data-testid="stSidebar"] {{ width:min(18rem,78vw)!important; }}
[data-testid="stSidebar"]>div:first-child {{ width:min(18rem,78vw)!important; }}
[data-testid="stSidebar"] {{ background:{surface}; border-right:1px solid {border}; }}
[data-testid="stSidebar"] * {{ color:{text}; }}
h1,h2,h3 {{ color:{text}; letter-spacing:-0.025em; }}
.stCaption,small {{ color:{muted}; }}
[data-testid="stMetric"] {{ background:{surface}; border:1px solid {border}; border-radius:14px; padding:16px 18px; box-shadow:0 5px 20px rgba(15,40,60,.05); }}
[data-testid="stMetricLabel"] {{ color:{muted}; }}
.stButton>button, .stDownloadButton>button {{ border-radius:10px; border:1px solid #087E8B; font-weight:650; min-height:2.6rem; }}
.stButton>button[kind="primary"] {{ background:#087E8B; color:#fff; }}
[data-testid="stFileUploader"] {{ background:{surface}; border:1px dashed #087E8B; border-radius:14px; padding:10px; }}
[data-testid="stTabs"] button {{ font-weight:600; }}
[data-testid="stExpander"] {{ border:1px solid {border}; border-radius:10px; }}
div[data-testid="stAlert"] {{ border-radius:12px; }}
</style>
""",unsafe_allow_html=True)

selected=registry().get("selected_model",{})
with st.sidebar:
    st.markdown("### ◈ DermaScan AI PRO")
    st.caption("LOCAL DERMATOLOGY RESEARCH WORKSTATION")
    st.success("Research only · no diagnosis")
    st.write(f"**Production model:** {_model_label(selected.get('name','Unavailable'))}")
    st.caption("Images stay in the current local session by default.")

lang=settings.get("language","English")
pages={
    "AI Skin Scanner": [
        st.Page(v4_homepage,title="AI Skin Scanner · Home",icon=":material/biotech:",default=True),
    ],
    "Advanced Research Tools": [
        st.Page(new_research_examination,title=label(lang,"examination"),icon=":material/assignment_add:"),
        st.Page(ai_image_prediction,title="Legacy Prediction Workspace",icon=":material/analytics:"),
        st.Page(digital_dermoscopy_studio,title="Digital Dermoscopy Studio",icon=":material/image_search:"),
        st.Page(advanced_segmentation_lab,title="Advanced Segmentation Laboratory",icon=":material/polyline:"),
        st.Page(differential_classification,title="Differential Classification",icon=":material/difference:"),
        st.Page(abcde_analysis,title="ABCDE Feature Analysis",icon=":material/diagnosis:"),
        st.Page(explainable_ai_studio,title="Explainable AI Studio",icon=":material/center_focus_strong:"),
        st.Page(explanation_capabilities,title="Evidence and Explainability Methods",icon=":material/neurology:"),
    ],
    "Case Management": [
        st.Page(patient_reported_history,title=label(lang,"history"),icon=":material/clinical_notes:"),
        st.Page(anatomical_mapping,title="Anatomical Lesion Mapping",icon=":material/accessibility_new:"),
        st.Page(case_management,title=label(lang,"cases"),icon=":material/folder_managed:"),
        st.Page(longitudinal_comparison,title="Longitudinal Image Comparison",icon=":material/timeline:"),
        st.Page(reviewer_mode,title=label(lang,"review"),icon=":material/rate_review:"),
        st.Page(batch_classification,title="Batch Examination",icon=":material/library_add_check:"),
    ],
    "Dataset Analytics": [
        st.Page(advanced_image_analysis,title="Advanced Image Analytics",icon=":material/analytics:"),
        st.Page(dataset_analytics,title="Dataset Intelligence",icon=":material/monitoring:"),
    ],
    "Model Performance": [
        st.Page(model_performance,title="Model Performance",icon=":material/query_stats:"),
        st.Page(model_agreement_analysis,title="Model Consensus Analysis",icon=":material/hub:"),
        st.Page(image_comparison,title="Algorithm and Image Comparison",icon=":material/compare:"),
    ],
    "Reports": [
        st.Page(research_report_center,title="Research Report Center",icon=":material/description:"),
        st.Page(voice_report,title="Offline Voice Report",icon=":material/record_voice_over:"),
        st.Page(prediction_history,title="Examination History",icon=":material/history:"),
    ],
    "Settings": [
        st.Page(research_assistant,title="Offline Research Assistant",icon=":material/help_outline:"),
        st.Page(lesion_encyclopedia,title="Skin Lesion Encyclopedia",icon=":material/menu_book:"),
        st.Page(system_monitor,title="System Monitor",icon=":material/memory:"),
        st.Page(application_settings,title="Application Settings",icon=":material/settings:"),
        st.Page(about_documentation,title="Documentation",icon=":material/info:"),
    ],
}
navigation=st.navigation(pages,position="sidebar",expanded=False)
navigation.run()
