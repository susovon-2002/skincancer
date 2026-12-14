# Streamlit Community Cloud deployment

## Cloud setup

1. Use the repository root and set the entrypoint to `app.py`.
2. In the deployment form's **Advanced settings**, select **Python 3.11**. Community Cloud does not select the Python version from `requirements.txt`; an existing app's Python version cannot be changed in place, so recreate the app if it was initially deployed with Python 3.14.
3. Keep the root `requirements.txt`, `.streamlit/config.toml`, and `packages.txt` in the deployed branch.
4. Deploy on CPU. This build uses TensorFlow CPU and CPU XGBoost; no CUDA toolkit or GPU package is needed.

Community Cloud copies the repository working tree and starts from its root, so runtime paths are rooted with `pathlib` and production artifacts must remain under `models/`. See the [Streamlit file organization guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization), [Python version guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python), and [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Dependency compatibility

The pins intentionally match the serialized artifacts already in this project. Do not upgrade these independently without running the inference verification first.

| Component | Pinned version | Reason |
| --- | --- | --- |
| Python | 3.11 | Matches the local training environment and has binary wheels for the pinned inference stack. |
| TensorFlow CPU / Keras | 2.16.2 / 3.3.3 | Matches the existing `.keras` artifacts; CPU build avoids GPU extras. |
| NumPy / Pandas | 1.26.4 / 2.2.3 | Matches the current environment and TensorFlow 2.16 constraints. |
| SciPy | 1.14.1 | Has a CPython 3.11 Linux wheel; avoids the source build and missing `gfortran` failure seen under Python 3.14. |
| scikit-learn / Joblib | 1.5.2 / 1.4.2 | Preserves compatibility with the existing serialized estimators. |
| XGBoost | 2.1.2 | Matches the serialized hybrid estimator. |
| OpenCV | `opencv-python-headless` 4.10.0.84 | Provides image operations without GUI/X11 dependencies. |
| Streamlit | 1.40.2 | Preserves the app's `st.Page` / `st.navigation` behavior. |
| Reports and graphics | ReportLab 4.2.5 / python-docx 1.2.0 / Matplotlib 3.9.2 / Plotly 5.24.1 / OpenPyXL 3.1.5 | Covers the existing PDF, Word, chart, and spreadsheet paths with Python 3.11 wheels. |

The app does not import PyTorch. SHAP and offline speech (`pyttsx3`) are optional; if absent, those pages show an unavailable-feature message, and neither is needed for prediction, reports, or the supported Grad-CAM views. They are not included in the inference install. Optuna and Seaborn are confined to `requirements-training.txt`; pytest is confined to `requirements-dev.txt`. `packages.txt` supplies Debian's `libgomp1` runtime used by CPU numerical libraries. `opencv-python-headless` avoids GUI libraries. No compiler or Fortran toolchain is needed.

## Memory and loading

Models are loaded only when a prediction or explanation requests them. `st.cache_resource` keeps at most one Keras artifact, one Joblib artifact, and one embedding encoder in process memory; the ensemble loads and scores its members sequentially. Secondary evaluation graphs are generated only in Advanced Research Mode. The app reads saved evaluation predictions, not the original image collection.

The local Python 3.11 verification process peaked at 629 MB RSS while it ran the real ensemble, rejected a corrupt image, and generated both explanation maps. Allow roughly 0.8–1.5 GB for a Linux Community Cloud process because its allocator and host differ; that range is an estimate, not a Cloud measurement. Watch memory after the first deployed inference. The retained production artifacts occupy about 376 MB on disk. The pinned CPU TensorFlow wheel is about 214 MB before installation.

## What is excluded

The ignore rules exclude the local source collection, training checkpoints, cached embeddings, training-only result tables, intermediate predictions, and smoke-test outputs from the current deployment tree. They do not delete local files. Production artifacts and the saved held-out evaluation inputs required by the application remain tracked.

The source collection and checkpoints were present in earlier Git history. Removing them from the current tree does not erase old commits, clones, or downloads. A full history rewrite would be required to remove those historical blobs and is outside this deployment configuration change.

## Local verification

From the repository root on Python 3.11:

```powershell
python -m pip install -r requirements.txt
python -m pip check
python verify_inference.py
python -m pytest -q
python -m streamlit run app.py
```

For local training or development only, install `requirements-training.txt` or `requirements-dev.txt`. Do not run training on Community Cloud.

Checks already run for this change:

- The pinned requirements resolved with `--only-binary=:all:` under local Python 3.11; `pip check` is clean.
- All 18 direct dependencies have CPython 3.11 Linux wheels; the direct wheel set is 537 MB. This confirms the old source-build cause is avoided when Cloud uses Python 3.11.
- A fresh Python 3.11 environment installed the entire inference requirements with `--only-binary=:all:`; `pip check` and imports of all required packages passed.
- The project test suite passes in that clean environment: 35 passed. Tests cover disease graphs and explanations, history data, report sections, and actual PDF/DOCX output. Matplotlib emits 14 deprecation warnings from its bundled font parser.
- Streamlit `AppTest` starts `app.py` without exceptions; a fresh server returned HTTP 200 from `/_stcore/health`.
- Real held-out ensemble inference in the clean environment produced the seven expected class keys and normalized scores in 24.23 seconds; peak RSS was 557 MiB. A separate CNN check produced finite 28 × 28 Grad-CAM and Grad-CAM++ maps. Earlier end-to-end checks also verified corrupt-image rejection.
- Git LFS `fsck` passed. All 25 production artifact files are hydrated, registry paths match Linux case exactly, and their SHA-256 values match the pre-change baseline (0 changed, 0 missing).

The local `.python-version` file selects 3.11.9 for development tools that honor it. It does not select the Community Cloud runtime; choose Python 3.11 manually in Advanced settings.
