import json
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import RESULTS, CLASS_CODES
st.title("Model Evaluation")
p = RESULTS / "metrics" / "test_metrics.json"
if p.exists():
    d=json.loads(p.read_text()); st.caption("Untouched test-set evaluation")
    st.metric("Macro F1", f"{d['macro_f1']:.3f}"); st.metric("Balanced accuracy", f"{d['balanced_accuracy']:.3f}")
    cm=pd.DataFrame(d["confusion_matrix"], index=CLASS_CODES, columns=CLASS_CODES)
    st.plotly_chart(px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual", color="Count")), use_container_width=True)
    st.json(d["classification_report"])
else: st.info("Run `python evaluate.py` after model selection. No test metrics exist yet.")
