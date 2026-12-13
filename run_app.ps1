$ErrorActionPreference = 'Stop'
if (Test-Path .\.venv\Scripts\streamlit.exe) {
  & .\.venv\Scripts\streamlit.exe run app.py
} else {
  py -3.11 -m streamlit run app.py
}
