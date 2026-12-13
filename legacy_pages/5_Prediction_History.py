import pandas as pd
import streamlit as st
from src.database import list_predictions, clear_history, delete_prediction
st.title("Prediction History")
st.caption("History is local and opt-in. Uploaded images are never stored.")
if st.button("Clear all history"): clear_history(); st.rerun()
rows=list_predictions()
if rows:
    df=pd.DataFrame(rows,columns=["id","timestamp","model","predicted_class","probability","uncertain","elapsed_seconds"])
    st.dataframe(df); st.download_button("Export CSV",df.to_csv(index=False),"prediction_history.csv")
    row_id=st.number_input("Delete record ID",min_value=1,step=1)
    if st.button("Delete record"): delete_prediction(row_id); st.rerun()
else: st.info("No predictions saved. Enable history only when explicitly requested.")
