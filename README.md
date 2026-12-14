# DermaScan AI

## Streamlit Community Cloud

The production inference environment uses Python 3.11. Select **Python 3.11** in Streamlit Community Cloud's **Advanced settings** before deploying this repository's `main` branch with `app.py` as the entrypoint. The root `requirements.txt` is pinned to the compatible CPU inference stack, and `packages.txt` supplies the required Linux OpenMP runtime. Community Cloud does not infer its Python version from `.python-version`; that file is for local development. If an app was created with Python 3.14, delete and redeploy it to select Python 3.11. See [DEPLOYMENT.md](DEPLOYMENT.md) for the compatibility report, verification commands, memory guidance, and limitations.

For local development, `.python-version` records Python 3.11.9. Create an environment with `py -3.11 -m venv .venv` on Windows, or `python3.11 -m venv .venv` on Linux/macOS, then install `requirements.txt` for inference. Use `requirements-dev.txt` for the development and test environment.

## V3 research workspace

Launch the local Streamlit application from the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8504
```

V3 adds consent-gated case and examination records in `results/research_cases.sqlite3`, separate optional image storage, reviewer notes, history comparison, on-demand research reports, translated navigation/report headings (English, Hindi, Bengali), and local image inspection tools. Reports and exports are generated on demand. The V3 case database does not replace the older prediction-history database. Case records can be exported and deleted from Case Management; retention cleanup is available in Application Settings.

The segmentation, color/texture, image-quality, ABCDE-like, longitudinal, and display enhancement tools are experimental image descriptors. They do not confirm lesion boundaries, disease, change over time, or calibrated size. Millimeter estimates use only a scale length entered by the user and are not independently validated. Classification remains the existing production model and its output is unchanged. The app displays research-use limitations and does not provide diagnosis or treatment advice.

Optional capabilities are detected at runtime. Voice narration requires `pyttsx3`; spreadsheet export requires `openpyxl`; SHAP explanations require the `shap` package. If unavailable, the page explains that limitation and keeps CSV/JSON/PDF alternatives. Language coverage is currently navigation and report headings, not every widget or educational paragraph. Explainability methods are available only for compatible TensorFlow model architectures.

## V4 examination-first homepage

The default route is now an upload-first image examination page. It calls the existing registry-selected inference helper and adds a lightweight scan overlay while the real validation, quality assessment, inference, segmentation, and requested image-feature stages run. Results use the full seven disease names, show all seven model scores, and keep the existing uncertainty decision. Image, analysis arrays, and the current result are kept in the active Streamlit session; the V4 page does not write examination uploads to disk or to the history database. A PDF includes the original image only after a separate per-examination consent checkbox is selected.

The grouped tabs contain image/segmentation views, optional color and texture charts, experimental ABCDE descriptors, on-demand Grad-CAM/Grad-CAM++, sequential saved-model comparisons, and PDF/CSV/JSON/PNG/ZIP exports. Segmentation and image descriptors are experimental; Grad-CAM is available only for architectures exposing a supported convolutional layer. The selected weighted ensemble, 25 model/calibration artifacts, and the held-out prediction output were hash/output checked before and after the redesign. No training, fine-tuning, dataset edits, or metric changes were run.

DermaScan AI is a local research framework for seven-class dermoscopic image classification using the original HAM10000 JPGs. It includes dataset auditing, lesion/duplicate-aware splitting, handcrafted feature baselines, optional Keras transfer learning, image prediction, a Streamlit interface, and local report/history utilities.

> **Research use only.** This software is not a medical device and does not provide a confirmed diagnosis. A dermatologist must assess clinical concerns. Model probabilities are not clinical risk estimates.

## Current workspace state

The workspace includes the extracted source images and metadata under `dataset/HAM10000`. Audit found 10,015 unique image IDs, 10,015 valid source JPGs, no missing or corrupted images, no invalid labels, and no metadata label conflicts. Image dimensions were 600 × 450. Class counts matched the expected HAM10000 counts. Patient identifiers were unavailable. Two exact duplicate groups and 429 close DCT perceptual-hash pairs were recorded. The group-aware split contains 7,153 training, 1,431 validation, and 1,431 test images. Production models are available under `models/`, with the validation-selected weighted ensemble recorded in the registry. Saved held-out evaluation covers 1,431 test images; the current report shows 74.0% accuracy, 0.545 macro F1, and 0.605 balanced accuracy. Smoke-only candidate artifacts are under `models/smoke/` and are excluded from production selection.

## Requirements and installation

Use Python 3.11 on Windows 11 (16 GB RAM CPU profile). The detected CPU is AMD Ryzen 5 7430U, 6 physical / 12 logical cores. After dataset extraction and environment setup, 208.32 GB disk space remained. The project found no NVIDIA GPU; TensorFlow 2.16.2 is installed in `.venv` and reports no CUDA device. Native Windows TensorFlow is CPU-oriented; CUDA GPU training should be configured under WSL2 separately. The project defaults to image size 224, batch size 8, and limited data parallelism.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python check_system.py
```

`setup.ps1` performs the environment setup. Installing the pinned TensorFlow stack may take several minutes and a few GB. Full training is intentionally a separate user-initiated step.

## Dataset preparation

The project never removes or writes into the original ZIP. Safe extraction checks every output path, writes only JPG/JPEG images and `HAM10000_metadata.csv`, skips derived HMNIST tables, and refuses to overwrite existing files.

```powershell
python prepare_data.py                 # inspect the archive and show the extraction command
python prepare_data.py --extract       # safely extract, audit, make splits, and generate EDA
python prepare_data.py                 # re-audit existing extracted images (takes several minutes)
```

For a custom archive/destination:

```powershell
python prepare_data.py --extract --archive "D:\data\archive.zip" --destination "D:\data\HAM10000"
```

Audit outputs are written under `results/`: `dataset_audit.json`, `dataset_summary.csv`, `duplicate_images.csv`, `invalid_images.csv`, `class_distribution.csv`, and `clean_dataset_manifest.csv`. Group-aware splits are written to `dataset/splits/`. SHA-256 hashes and perceptual hashes are computed from validated files. Known duplicate and lesion groups are kept in one partition. HAM10000 does not supply a verified patient identifier; patient-level independence cannot be guaranteed. Review audit findings before model fitting.

The pipeline derives counts from files and metadata; expected counts are not treated as facts. Metadata label conflicts and invalid or missing image records are recorded in audit outputs. The original expected class mapping is stored in `models/registry/class_mapping.json`.

## Training and evaluation

```powershell
python train.py --mode smoke                 # small bounded feature/model pipeline; not final metrics
python train.py --mode ml                     # compare handcrafted ML models using validation only
python train.py --mode dl --model cnn
python train.py --mode dl --model efficientnetb0
python train.py --mode dl --model mobilenetv3
python optimize.py --trials 20                 # grouped CV on training partition only
python build_ensemble.py                       # compare validation-only probability blends
python evaluate.py                            # one final test evaluation after selection
python -m pytest tests/
```

The ML baseline registry includes RBF SVM, Random Forest, Extra Trees, Logistic Regression, and XGBoost with class weighting where supported. A bounded Optuna search tunes SVM parameters using training-only grouped cross-validation. A small set of equal probability blends is compared on validation only; the single model is retained if it scores better. Production ML training fits scalar temperature scaling on validation probabilities; inference applies it when the selected artifact has a calibration file. The DL builder supports custom CNN, EfficientNetB0, MobileNetV3Small, DenseNet121, and ResNet50; TensorFlow is imported lazily. Validation macro F1 selects among ML candidates. Test data is not used for selection. Grad-CAM and Grad-CAM++ are implemented for compatible CNN models. Transfer training first fits a frozen head, then fine-tunes the final 30 non-batch-normalization backbone layers at a lower learning rate. It selects the checkpoint by validation loss. Test-time augmentation and full DL/ML ensemble selection are not implemented.

Smoke mode is a code-path check only. It must not be reported as model performance. Production models, registry/calibration files, resume checkpoints, and saved evaluation outputs are included in this repository; temporary feature caches, logs, and local databases are excluded. The saved test metrics describe this dataset split and are not estimates of clinical performance.

## Run Streamlit

```powershell
streamlit run app.py
# or
.\run_app.ps1
```

The home page supports local single-image inference once a model exists. Pages provide dataset analysis, model comparison, evaluation, batch prediction, local prediction history, lesion information, and methodology. The PDF report is a research summary. The PDF/image path is temporary/local; the user explicitly accepts a research prediction before inference. Prediction history utilities store metadata only and are not silently written by image inference.

## Architecture

```mermaid
flowchart LR
  A[HAM10000 ZIP] --> B[Safe source extraction]
  B --> C[Metadata and image audit]
  C --> D[SHA-256 and perceptual duplicate groups]
  D --> E[Lesion-group stratified splits]
  E --> F[Handcrafted descriptors]
  E --> G[TensorFlow image pipeline]
  F --> H[ML candidates]
  G --> I[Custom CNN and transfer models]
  H --> J[Validation macro F1 selection]
  I --> J
  J --> K[One-time held-out test evaluation]
  J --> L[Streamlit local inference]
  L --> M[Optional PDF report]
```

## Methods and limitations

Class order is fixed as `akiec, bcc, bkl, df, mel, nv, vasc`. Training augmentations are applied only in the training dataset pipeline and use flips, right-angle rotations, and small brightness changes. Image quality scores are screening heuristics, not clinical quality criteria. The initial handcrafted feature baseline uses HOG, LBP, GLCM, color histograms, color moments, and entropy. Features are cached on disk.

The research dataset has substantial class imbalance, repeated images by lesion, and limited population/device coverage. Patient independence is not assured. No external validation is included. Calibration is available for trained ML candidates only; confidence intervals are not implemented. `uncertain` uses a transparent maximum-probability, top-margin, and normalized-entropy heuristic and is not a calibrated reject option. Grad-CAM methods are library helpers and are not wired into the current prediction UI. DullRazor hair removal, lesion segmentation, brightness/contrast dataset-wide analysis, MixUp/CutMix, staged backbone fine-tuning, history opt-in from the prediction page, and extensive ROC/PR result dashboards remain future work.

The Python 3.11 pinned environment passed the automated test suite (9 tests), the bounded ML smoke command, and a Streamlit startup health check (HTTP 200). The smoke metrics are deliberately not presented as final model performance.

## Dataset citation

HAM10000: Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data* 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161. Follow the dataset's original access and license terms.

## Dataset redistribution note

This repository includes the extracted HAM10000 images and metadata for reproducibility. The dataset provider identifies HAM10000 as non-commercial research data ([dataset information and terms](https://complexity.cecs.ucf.edu/ham10000/)); users must follow the original terms, provide the citation above, and verify that their intended use is permitted. Model weights and other artifacts trained from this dataset may also be subject to the dataset terms. The original 5.2 GB source archive is not stored here because the extracted source images and metadata are included.

## Troubleshooting

- Missing metadata: place `HAM10000_metadata.csv` within `dataset/HAM10000` or rerun safe extraction.
- Insufficient free space: extraction writes a full image copy (roughly the archive's image payload); check free space before `--extract`.
- Missing TensorFlow: activate the Python 3.11 environment and install `requirements.txt`.
- Windows GPU not detected: use a compatible WSL2 Linux/CUDA environment; do not assume GPU availability.
- Empty splits: inspect metadata labels and valid image coverage in `results/dataset_audit.json`.
- No prediction model: run an ML or DL training command after preparing data.
