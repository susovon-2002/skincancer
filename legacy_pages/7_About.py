import streamlit as st
st.title("About DermaScan AI")
st.markdown("""A local research application for seven-class classification on dermoscopic images.

**Method:** lesion and duplicate-group-aware train/validation/test splitting; handcrafted ML baselines and optional transfer learning; model selection on validation macro F1; final evaluation only on the held-out test partition.

**Known limits:** The source collection contains repeated lesion images and lacks verified patient identifiers. Patient independence cannot be guaranteed. The source collection is not a substitute for prospective clinical validation or diverse real-world imaging. Probability estimates are not clinical risk estimates.

**Privacy:** inference is local. Prediction history is optional and stores metadata only; uploaded images are not saved by default.

Research and education only. Not a medical device or diagnosis.
""")
