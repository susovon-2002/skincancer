import tempfile
from pathlib import Path
import pandas as pd
import streamlit as st
from src.config import MODELS
from src.inference import predict_image
st.title("Batch Prediction")
st.caption("Files are processed locally and not stored as a history by default.")
models=list((MODELS/"ml").glob("*.joblib"))+list((MODELS/"dl").glob("*.keras"))+list((MODELS/"ensemble").glob("*.json"))
uploads=st.file_uploader("Choose images", type=["jpg","jpeg","png"], accept_multiple_files=True)
if uploads and models and st.button("Classify batch"):
    results=[]; bar=st.progress(0)
    for i,u in enumerate(uploads):
        with tempfile.NamedTemporaryFile(suffix=Path(u.name).suffix, delete=False) as f:
            f.write(u.getvalue()); temp=Path(f.name)
        try: results.append({"file":u.name, **predict_image(temp,models[0])})
        finally: temp.unlink(missing_ok=True)
        bar.progress((i+1)/len(uploads))
    df=pd.DataFrame([{k:r[k] for k in ("file","predicted_code","predicted_name","probability","uncertain","elapsed_seconds")} for r in results])
    st.dataframe(df); st.download_button("Download CSV",df.to_csv(index=False),"predictions.csv","text/csv")
elif uploads and not models: st.info("Train a model first to enable batch prediction.")
