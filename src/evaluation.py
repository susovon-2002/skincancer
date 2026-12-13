"""One-time untouched test evaluation of the validation-selected production artifact."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,classification_report,
    confusion_matrix,roc_auc_score,roc_curve,precision_recall_curve,average_precision_score,recall_score)
from .config import ROOT,SPLIT_ROOT,RESULTS,MODELS,CLASS_CODES


def _raw_probabilities(name: str, frame: pd.DataFrame, registry: dict, cache_tag: str="test") -> np.ndarray:
    import joblib
    candidate=registry["candidates"][name]; kind=candidate["kind"]
    artifact=MODELS/candidate["path"]
    if kind=="ensemble":
        bundle=json.loads(artifact.read_text(encoding="utf-8")); probabilities=np.zeros((len(frame),7),dtype=np.float64)
        for member in bundle["members"]:
            member_probs=_candidate_probabilities(member["name"],frame,registry,cache_tag)
            probabilities+=float(member["weight"])*member_probs
        return probabilities
    if kind=="dl":
        import tensorflow as tf
        from .dl_models import load_model as load_dl_model
        model=load_dl_model(tf,artifact,compile=False)
        paths=frame.image_path.astype(str).to_numpy()
        ds=tf.data.Dataset.from_tensor_slices(paths)
        ds=ds.map(lambda p:tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(p),channels=3),(int(model.input_shape[1]),int(model.input_shape[2]))),num_parallel_calls=2).batch(8).prefetch(1)
        return model.predict(ds,verbose=0)
    bundle=joblib.load(artifact); model=bundle.get("model",bundle)
    if kind=="hybrid" or "EfficientNetB0" in bundle.get("feature_source",""):
        from .deep_features import extract_dataset_embeddings
        encoder=MODELS/"dl"/"efficientnetb0.keras"
        X=extract_dataset_embeddings(frame,encoder,ROOT/"features"/"efficientnetb0_embeddings"/cache_tag)
    else:
        from .training import _load_features
        X=_load_features(frame,ROOT/"features"/"handcrafted")
    raw=model.predict_proba(X); probabilities=np.zeros((len(frame),7),dtype=np.float64)
    for column,label in enumerate(model.classes_): probabilities[:,CLASS_CODES.index(str(label))]=raw[:,column]
    return probabilities


def _candidate_probabilities(name: str,frame: pd.DataFrame,registry: dict,cache_tag: str="test") -> np.ndarray:
    probabilities=_raw_probabilities(name,frame,registry,cache_tag)
    calibration=registry["candidates"][name].get("calibration")
    if calibration:
        path=MODELS/calibration
        if path.exists():
            from .calibration import apply_temperature
            temperature=json.loads(path.read_text(encoding="utf-8"))["temperature"]
            probabilities=apply_temperature(probabilities,temperature)
    return probabilities


def evaluate(model_name: str | None = None) -> dict:
    split_path=SPLIT_ROOT/"test.csv"
    if not split_path.exists(): raise FileNotFoundError("Test split missing; run dataset preparation first.")
    registry_path=MODELS/"registry"/"model_registry.json"
    if not registry_path.exists(): raise FileNotFoundError("No production model registry exists. Train candidates first.")
    registry=json.loads(registry_path.read_text(encoding="utf-8"))
    selected=model_name or registry.get("selected_model",{}).get("name")
    if not selected or selected not in registry.get("candidates",{}): raise FileNotFoundError("No validation-selected production model is available.")
    test=pd.read_csv(split_path); y=test.dx.to_numpy()
    probabilities=_candidate_probabilities(selected,test,registry)
    if probabilities.shape!=(len(test),7): raise ValueError(f"Expected {len(test)} seven-class probability rows, got {probabilities.shape}")
    predicted=np.asarray(CLASS_CODES)[probabilities.argmax(axis=1)]
    recall=recall_score(y,predicted,labels=list(CLASS_CODES),average=None,zero_division=0)
    confidence=probabilities.max(axis=1); correct=(predicted==y).astype(float)
    ece=0.0; bins=np.linspace(0,1,11)
    for lower,upper in zip(bins[:-1],bins[1:]):
        mask=(confidence>=lower)&(confidence<(upper if upper<1 else upper+1e-9))
        if mask.any(): ece+=float(mask.mean())*abs(float(correct[mask].mean())-float(confidence[mask].mean()))
    y_onehot=np.eye(7)[pd.Categorical(y,categories=CLASS_CODES).codes]
    try: macro_auc=float(roc_auc_score(y_onehot,probabilities,average="macro",multi_class="ovr"))
    except ValueError: macro_auc=None
    result={"model":selected,"artifact":registry["candidates"][selected]["path"],"split":"test","n":len(test),
        "accuracy":float(accuracy_score(y,predicted)),"macro_f1":float(f1_score(y,predicted,labels=list(CLASS_CODES),average="macro",zero_division=0)),
        "balanced_accuracy":float(balanced_accuracy_score(y,predicted)),"melanoma_sensitivity":float(recall[CLASS_CODES.index("mel")]),
        "per_class_recall":{code:float(value) for code,value in zip(CLASS_CODES,recall)},"macro_roc_auc_ovr":macro_auc,
        "multiclass_brier_score":float(np.mean(np.sum((probabilities-y_onehot)**2,axis=1))),
        "top_label_expected_calibration_error_10_bins":float(ece),"calibration_applied":bool(registry["candidates"][selected].get("calibration")),
        "classification_report":classification_report(y,predicted,labels=list(CLASS_CODES),output_dict=True,zero_division=0),
        "confusion_matrix":confusion_matrix(y,predicted,labels=list(CLASS_CODES)).tolist(),
        "class_order":list(CLASS_CODES),"probability_rows_sum_to_one":bool(np.allclose(probabilities.sum(axis=1),1,atol=1e-5)),
        "selection_was_validation_only":True,"patient_independence_guaranteed":False}
    # Stratified-by-image bootstrap; interpret CIs cautiously because verified patient IDs are unavailable.
    rng=np.random.default_rng(42); f1_samples=[]; n=len(y)
    for _ in range(300):
        idx=rng.integers(0,n,n)
        if len(set(y[idx]))<7: continue
        f1_samples.append(f1_score(y[idx],predicted[idx],labels=list(CLASS_CODES),average="macro",zero_division=0))
    if f1_samples: result["macro_f1_image_bootstrap_95ci"]=[float(x) for x in np.quantile(f1_samples,[.025,.975])]
    results_dir=RESULTS/"metrics"; results_dir.mkdir(parents=True,exist_ok=True)
    (results_dir/"test_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pred_dir=RESULTS/"predictions"; pred_dir.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame({"image_id":test.image_id,"true_label":y,"predicted_label":predicted})
    for i,code in enumerate(CLASS_CODES): frame[f"p_{code}"]=probabilities[:,i]
    frame.to_csv(pred_dir/"test_predictions.csv",index=False)
    _write_test_charts(y,predicted,probabilities,result)
    registry["final_test_evaluated"]=True; registry["test_evaluated_model"]=selected
    registry["test_metrics_summary"]={k:result[k] for k in ("accuracy","macro_f1","balanced_accuracy","melanoma_sensitivity","macro_roc_auc_ovr")}
    registry_path.write_text(json.dumps(registry,indent=2),encoding="utf-8")
    return result


def _write_test_charts(y,predicted,probabilities,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    out=RESULTS/"charts"; out.mkdir(parents=True,exist_ok=True)
    cm=np.asarray(result["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(8,7)); sns.heatmap(cm,annot=True,fmt="d",xticklabels=CLASS_CODES,yticklabels=CLASS_CODES,cmap="mako",ax=ax)
    ax.set(xlabel="Predicted",ylabel="True",title="Held-out test confusion matrix"); fig.tight_layout(); fig.savefig(out/"confusion_matrix_test.png",dpi=180); plt.close(fig)
    ycode=pd.Categorical(y,categories=CLASS_CODES).codes; onehot=np.eye(7)[ycode]
    fig,ax=plt.subplots(figsize=(8,6))
    for i,code in enumerate(CLASS_CODES):
        fpr,tpr,_=roc_curve(onehot[:,i],probabilities[:,i]); auc=roc_auc_score(onehot[:,i],probabilities[:,i])
        ax.plot(fpr,tpr,label=f"{code} AUC {auc:.3f}")
    ax.plot([0,1],[0,1],"--",color="gray"); ax.set(xlabel="False positive rate",ylabel="True positive rate",title="One-vs-rest ROC (test)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"roc_curves_test.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6))
    for i,code in enumerate(CLASS_CODES):
        precision,recall,_=precision_recall_curve(onehot[:,i],probabilities[:,i]); ap=average_precision_score(onehot[:,i],probabilities[:,i])
        ax.plot(recall,precision,label=f"{code} AP {ap:.3f}")
    ax.set(xlabel="Recall",ylabel="Precision",title="One-vs-rest precision-recall (test)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"precision_recall_test.png",dpi=180); plt.close(fig)
    conf=probabilities.max(axis=1); pred=(probabilities.argmax(axis=1)==ycode).astype(float); edges=np.linspace(0,1,11)
    avg=[]; acc=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(conf>=lo)&(conf<(hi if hi<1 else hi+1e-9))
        if mask.any(): avg.append(float(conf[mask].mean())); acc.append(float(pred[mask].mean()))
    fig,ax=plt.subplots(figsize=(6,6)); ax.plot([0,1],[0,1],"--",color="gray"); ax.plot(avg,acc,"o-")
    ax.set(xlabel="Mean predicted confidence",ylabel="Empirical accuracy",title="Top-label calibration (test)",xlim=(0,1),ylim=(0,1))
    fig.tight_layout(); fig.savefig(out/"calibration_test.png",dpi=180); plt.close(fig)
    recalls=result["per_class_recall"]
    fig,ax=plt.subplots(figsize=(8,5)); ax.bar(list(recalls),list(recalls.values()),color="#A43D58"); ax.set(ylim=(0,1),ylabel="Recall",title="Per-class recall (test)")
    fig.tight_layout(); fig.savefig(out/"per_class_recall_test.png",dpi=180); plt.close(fig)
