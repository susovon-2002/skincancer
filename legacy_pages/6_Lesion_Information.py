import streamlit as st
from src.config import CLASS_NAMES
st.title("Lesion Information")
st.warning("Educational context only. These descriptions are not a self-diagnosis guide.")
details={"akiec":"Precancerous keratinocyte lesions, including actinic keratoses and intraepithelial carcinoma.","bcc":"A common skin cancer arising from basal cells; clinical assessment is required.","bkl":"A group of benign keratosis-like lesions.","df":"A usually benign fibrous skin nodule.","mel":"A potentially serious malignant tumor of melanocytes; prompt professional assessment matters.","nv":"Melanocytic nevi, commonly called moles; appearance alone cannot establish diagnosis.","vasc":"Vascular lesions involving blood vessels; the category includes varied lesion types."}
for code,name in CLASS_NAMES.items():
    with st.expander(f"{code.upper()} — {name}"):
        st.write(details[code]); st.write("A dermatologist should assess a new, changing, bleeding, symptomatic, or concerning lesion.")
