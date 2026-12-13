"""Integrity checks on one held-out test image; never alter selection or thresholds."""
import json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from src.config import ROOT,MODELS,RESULTS,CLASS_CODES
from src.inference import predict_image
from src.preprocessing import load_rgb


def main():
    registry=json.loads((MODELS/"registry"/"model_registry.json").read_text(encoding="utf-8"))
    selected=registry.get("selected_model")
    if not selected: raise FileNotFoundError("No production model has been selected from validation results.")
    model_path=MODELS/selected["path"]
    test=pd.read_csv(ROOT/"dataset"/"splits"/"test.csv")
    row=test.iloc[0]; image_path=Path(row.image_path)
    prediction=predict_image(image_path,model_path)
    probabilities=np.asarray([prediction["probabilities"][c] for c in CLASS_CODES])
    assert probabilities.shape==(7,) and np.isfinite(probabilities).all() and np.isclose(probabilities.sum(),1,atol=1e-5)
    assert prediction["uncertain"] in (True,False)
    with tempfile.NamedTemporaryFile(suffix=".jpg",delete=False) as bad:
        bad.write(b"not an image"); bad_path=Path(bad.name)
    try:
        try: predict_image(bad_path,model_path)
        except (OSError,ValueError): rejected=True
        else: rejected=False
    finally: bad_path.unlink(missing_ok=True)
    if not rejected: raise AssertionError("Corrupted upload was not rejected")
    explain_path=MODELS/"dl"/"cnn.keras"; explanation_status="CNN artifact unavailable"
    if explain_path.exists():
        import tensorflow as tf
        from src.dl_models import load_model as load_dl_model
        from src.gradcam import gradcam
        from src.gradcam_plus import gradcam_plus
        model=load_dl_model(tf,explain_path,compile=False)
        image=load_rgb(image_path,int(model.input_shape[1])).astype(np.float32)
        heat=gradcam(model,image); heat_plus=gradcam_plus(model,image)
        if heat.ndim!=2 or heat_plus.ndim!=2 or not np.isfinite(heat).all() or not np.isfinite(heat_plus).all():
            raise AssertionError("Grad-CAM output is invalid")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        RESULTS.joinpath("charts").mkdir(parents=True,exist_ok=True)
        fig,axes=plt.subplots(1,3,figsize=(12,4)); axes[0].imshow(image.astype(np.uint8)); axes[0].set_title("Held-out image")
        axes[1].imshow(heat,cmap="jet"); axes[1].set_title("Grad-CAM")
        axes[2].imshow(heat_plus,cmap="jet"); axes[2].set_title("Grad-CAM++")
        for ax in axes: ax.axis("off")
        fig.tight_layout(); fig.savefig(RESULTS/"charts"/"gradcam_verification.png",dpi=180); plt.close(fig)
        explanation_status="Grad-CAM and Grad-CAM++ generated from trained CNN"
    result={"selected_model":selected["name"],"held_out_image_id":str(row.image_id),
            "true_label_recorded_for_integrity_check":str(row.dx),"predicted_class":prediction["predicted_code"],
            "seven_probabilities_sum_to_one":bool(np.isclose(probabilities.sum(),1,atol=1e-5)),
            "uncertainty_details":prediction["uncertainty_details"],"corrupted_upload_rejected":rejected,
            "explainability":explanation_status,"prediction_seconds":prediction["elapsed_seconds"]}
    out=RESULTS/"metrics"; out.mkdir(parents=True,exist_ok=True)
    (out/"inference_verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
