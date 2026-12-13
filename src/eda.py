"""Generate evidence-backed, static EDA charts from the audited manifest."""
from pathlib import Path
import pandas as pd
from .config import RESULTS


def generate_eda(manifest_path: Path = RESULTS / "clean_dataset_manifest.csv", output: Path = RESULTS / "charts") -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        from PIL import Image
    except ImportError as exc: raise RuntimeError("Install matplotlib, seaborn, and Pillow to generate EDA charts") from exc
    df = pd.read_csv(manifest_path); output.mkdir(parents=True, exist_ok=True); saved=[]
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5)); order=df.dx.value_counts().index
    sns.countplot(data=df, x="dx", order=order, ax=ax, color="#A43D58"); ax.set(title="HAM10000 class distribution", xlabel="Diagnosis code", ylabel="Image records")
    fig.tight_layout(); path=output/"class_distribution.png"; fig.savefig(path,dpi=180); plt.close(fig); saved.append(path)
    for col in ("age", "sex", "localization", "dx_type"):
        if col not in df: continue
        counts=df[col].fillna("Missing").value_counts().head(30)
        fig,ax=plt.subplots(figsize=(10,5)); counts.sort_values().plot.barh(ax=ax,color="#4C7982")
        ax.set(title=f"HAM10000 {col.replace('_',' ')} distribution",xlabel="Records",ylabel=col)
        fig.tight_layout(); path=output/f"{col}_distribution.png"; fig.savefig(path,dpi=180); plt.close(fig); saved.append(path)
    if {"width","height"}.issubset(df):
        fig,ax=plt.subplots(figsize=(8,5)); sns.scatterplot(data=df,x="width",y="height",hue="dx",alpha=.45,legend=False,ax=ax)
        ax.set(title="Image dimensions",xlabel="Width (pixels)",ylabel="Height (pixels)")
        fig.tight_layout(); path=output/"image_dimensions.png"; fig.savefig(path,dpi=180); plt.close(fig); saved.append(path)
    return saved
