import json
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import RESULTS
st.title("Dataset Analysis")
path = RESULTS / "dataset_audit.json"
if path.exists():
    audit = json.loads(path.read_text()); st.json(audit)
    csv = RESULTS / "class_distribution.csv"
    if csv.exists():
        df = pd.read_csv(csv); st.plotly_chart(px.bar(df, x="dx", y="count", title="Reference category counts"), use_container_width=True)
    manifest = RESULTS / "clean_dataset_manifest.csv"
    if manifest.exists():
        df = pd.read_csv(manifest)
        for col in ["age", "sex", "localization", "dx_type"]:
            if col in df:
                st.subheader(col.replace("_", " ").title())
                counts = df[col].fillna("Missing").value_counts().rename_axis(col).reset_index(name="count")
                st.plotly_chart(px.bar(counts, x=col, y="count"), use_container_width=True)
else: st.info("Run `python prepare_data.py --extract` followed by `python prepare_data.py` to audit the dataset.")
