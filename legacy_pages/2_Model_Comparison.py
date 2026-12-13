import json
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import RESULTS
st.title("Model Comparison")
p = RESULTS / "metrics" / "ml_validation.json"
if p.exists():
    data = json.loads(p.read_text()); df = pd.DataFrame(data["validation_metrics"]).T.reset_index(names="Model")
    st.caption("Validation results are for model selection; the held-out test set is not used here.")
    st.dataframe(df, use_container_width=True); st.plotly_chart(px.bar(df, x="Model", y="macro_f1", title="Validation macro F1"), use_container_width=True)
    st.success(f"Selected on validation macro F1: {data['selected_model']}")
else: st.info("No trained model results yet.")
