"""Plotly views based only on the saved held-out predictions and metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, precision_recall_curve, roc_curve,
                             roc_auc_score)

from src.config import CLASS_CODES, CLASS_NAMES, DATA_ROOT, RESULTS


def load_evaluation(results_root: Path = RESULTS) -> dict:
    """Load the stored test evaluation; verify any recomputation against it."""
    result={"available":False,"reason":"Stored held-out evaluation files are unavailable.","source":None}
    try:
        metric_file=results_root/"metrics"/"test_metrics.json"
        prediction_file=results_root/"predictions"/"test_predictions.csv"
        metrics=json.loads(metric_file.read_text(encoding="utf-8"))
        predictions=pd.read_csv(prediction_file)
    except (OSError,ValueError,KeyError) as exc:
        result["reason"]=f"Could not load saved evaluation artifacts: {exc}"; return result
    required={"true_label","predicted_label",*[f"p_{code}" for code in CLASS_CODES]}
    if not required.issubset(predictions.columns):
        result["reason"]="Saved prediction table lacks required labels or seven class score columns."; return result
    frame=predictions.dropna(subset=["true_label","predicted_label",*[f"p_{code}" for code in CLASS_CODES]]).copy()
    y_true=frame["true_label"].astype(str).str.lower().to_numpy()
    y_pred=frame["predicted_label"].astype(str).str.lower().to_numpy()
    if len(frame)==0 or not set(y_true).issubset(CLASS_CODES) or not set(y_pred).issubset(CLASS_CODES):
        result["reason"]="Saved prediction table contains no usable rows or unknown class codes."; return result
    scores=frame[[f"p_{code}" for code in CLASS_CODES]].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores<0).any() or not np.allclose(scores.sum(axis=1),1.0,atol=1e-4):
        result["reason"]="Saved test class scores are invalid; evaluation graphs were withheld."; return result
    labels=list(CLASS_CODES)
    matrix=confusion_matrix(y_true,y_pred,labels=labels)
    report=classification_report(y_true,y_pred,labels=labels,output_dict=True,zero_division=0)
    stored=np.asarray(metrics.get("confusion_matrix",[]),dtype=int)
    matches=stored.shape==matrix.shape and np.array_equal(stored,matrix)
    expected_n=int(metrics.get("n",len(frame)))
    if expected_n!=len(frame):
        result["reason"]=f"Saved test prediction count ({len(frame)}) does not match metric artifact ({expected_n}); conflicting artifacts were withheld."; return result
    result.update({"available":True,"reason":None,"source":str(prediction_file),"metrics_source":str(metric_file),
        "split":str(metrics.get("split","test")),"n":len(frame),"codes":labels,"names":[CLASS_NAMES[c] for c in labels],
        "y_true":y_true,"y_pred":y_pred,"scores":scores,"frame":frame,"confusion_matrix":matrix,
        "stored_confusion_matches_predictions":matches,
        "accuracy":float(report["accuracy"]),"macro_f1":float(report["macro avg"]["f1-score"]),
        "balanced_accuracy":float(balanced_accuracy_score(y_true,y_pred)),
        "macro_roc_auc_ovr":float(roc_auc_score(y_true,scores,labels=labels,multi_class="ovr",average="macro")),
        "classification_report":report,"stored_metrics":metrics})
    try:
        distribution=pd.read_csv(results_root/"class_distribution.csv")
        if {"dx","count"}.issubset(distribution.columns):
            result["dataset_distribution"]={str(r.dx).lower():int(r.count) for r in distribution.itertuples()}
        elif {"class","count"}.issubset(distribution.columns):
            result["dataset_distribution"]={str(r["class"]).lower():int(r["count"]) for _,r in distribution.iterrows()}
    except (OSError,ValueError,KeyError):
        result["dataset_distribution"]=None
    return result


def class_error_analysis(evaluation: dict, code: str) -> dict:
    """One-vs-rest test counts and the dominant observed confusions."""
    code=str(code).lower()
    if not evaluation.get("available") or code not in evaluation.get("codes",[]):
        return {"available":False,"reason":evaluation.get("reason","Evaluation is unavailable.")}
    i=evaluation["codes"].index(code); cm=evaluation["confusion_matrix"]; total=int(cm.sum())
    tp=int(cm[i,i]); actual=int(cm[i,:].sum()); predicted=int(cm[:,i].sum())
    fn=actual-tp; fp=predicted-tp; tn=total-tp-fn-fp
    actual_errors=sorted([(int(cm[i,j]),evaluation["codes"][j]) for j in range(len(cm)) if j!=i],reverse=True)
    fp_sources=sorted([(int(cm[j,i]),evaluation["codes"][j]) for j in range(len(cm)) if j!=i],reverse=True)
    return {"available":True,"code":code,"support":actual,"tp":tp,"fp":fp,"fn":fn,"tn":tn,
        "precision":float(evaluation["classification_report"][code]["precision"]),
        "recall":float(evaluation["classification_report"][code]["recall"]),
        "f1":float(evaluation["classification_report"][code]["f1-score"]),
        "specificity":tn/max(tn+fp,1),
        "most_common_missed_as":[{"count":count,"code":other} for count,other in actual_errors if count][:3],
        "false_positive_sources":[{"count":count,"code":other} for count,other in fp_sources if count][:3],
        "split":evaluation.get("split"),"n":total}


def build_figures(evaluation: dict, probabilities: dict | None = None, code: str | None = None) -> dict:
    if not evaluation.get("available"):
        return {"reason":evaluation.get("reason","Evaluation unavailable.")}
    codes=evaluation["codes"]; names=evaluation["names"]; report=evaluation["classification_report"]
    metrics=pd.DataFrame([{"Disease category":CLASS_NAMES[c],"Precision":report[c]["precision"],"Recall":report[c]["recall"],"F1-score":report[c]["f1-score"]} for c in codes])
    matrix=evaluation["confusion_matrix"]
    figures={
        "per_class_metrics":px.bar(metrics.melt(id_vars="Disease category",var_name="Metric",value_name="Score"),x="Score",y="Disease category",color="Metric",barmode="group",orientation="h",range_x=[0,1],title="Held-out test precision, recall, and F1"),
        "confusion":px.imshow(matrix,x=names,y=names,text_auto=True,color_continuous_scale="Blues",aspect="auto",labels={"x":"Predicted category","y":"True category","color":"Images"},title="Held-out test confusion matrix"),
        "normalized_confusion":px.imshow(matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1),x=names,y=names,text_auto=".1%",color_continuous_scale="Blues",aspect="auto",range_color=[0,1],labels={"x":"Predicted category","y":"True category","color":"Fraction of actual class"},title="Row-normalized held-out test confusion matrix"),
    }
    if probabilities:
        figures["current_scores"]=px.bar(pd.DataFrame([{"Disease category":CLASS_NAMES[c],"Model score":float(probabilities.get(c,0))} for c in codes]),x="Model score",y="Disease category",orientation="h",range_x=[0,1],title="Current image model scores")
        top=sorted(codes,key=lambda c:float(probabilities.get(c,0)),reverse=True)[:3]
        figures["top_three"]=px.bar(pd.DataFrame([{"Disease category":CLASS_NAMES[c],"Model score":float(probabilities[c])} for c in top]),x="Model score",y="Disease category",orientation="h",range_x=[0,1],title="Top three current model scores")
        margins=[]; entropies=[]
        for _,row in evaluation["frame"].iterrows():
            p=np.clip([float(row[f"p_{c}"]) for c in codes],1e-12,1)
            ordered=np.sort(p); margins.append(ordered[-1]-ordered[-2]); entropies.append(float(-(p*np.log(p)).sum()))
        figures["test_uncertainty"]=px.histogram(pd.DataFrame({"Top-two margin":margins,"Entropy (nats)":entropies}),x="Entropy (nats)",nbins=30,title="Saved test-set prediction entropy distribution")
        current=np.clip(list(probabilities.values()),1e-12,1)
        current_margin=float(np.sort(current)[-1]-np.sort(current)[-2]); current_entropy=float(-(current*np.log(current)).sum())
        figures["current_uncertainty"]=go.Figure(go.Bar(x=["Top-two margin","Entropy (nats)"],y=[current_margin,current_entropy],text=[f"{current_margin:.3f}",f"{current_entropy:.3f}"],textposition="auto"))
        figures["current_uncertainty"].update_layout(title="Current image uncertainty statistics")
    if evaluation.get("dataset_distribution"):
        figures["dataset_distribution"]=px.bar(pd.DataFrame([{"Disease category":CLASS_NAMES[c],"Images":evaluation["dataset_distribution"].get(c,0)} for c in codes]),x="Images",y="Disease category",orientation="h",title="HAM10000 dataset label distribution")
    roc_fig=go.Figure(); pr_fig=go.Figure(); calibration_fig=go.Figure()
    y_true=evaluation["y_true"]
    for i,c in enumerate(codes):
        binary=(y_true==c).astype(int); score=evaluation["scores"][:,i]
        if len(np.unique(binary))==2:
            fpr,tpr,_=roc_curve(binary,score); auc=roc_auc_score(binary,score)
            roc_fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"{CLASS_NAMES[c]} (AUC {auc:.3f})"))
            precision,recall,_=precision_recall_curve(binary,score)
            pr_fig.add_trace(go.Scatter(x=recall,y=precision,mode="lines",name=CLASS_NAMES[c]))
            actual,predicted=calibration_curve(binary,score,n_bins=10,strategy="quantile")
            calibration_fig.add_trace(go.Scatter(x=predicted,y=actual,mode="lines+markers",name=CLASS_NAMES[c]))
    roc_fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line={"dash":"dash","color":"gray"},name="Chance reference"))
    roc_fig.update_layout(title="One-versus-rest ROC from saved held-out predictions",xaxis_title="False-positive rate",yaxis_title="True-positive rate")
    pr_fig.update_layout(title="One-versus-rest precision-recall from saved held-out predictions",xaxis_title="Recall",yaxis_title="Precision")
    calibration_fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line={"dash":"dash","color":"gray"},name="Ideal calibration"))
    calibration_fig.update_layout(title="One-versus-rest calibration from saved test probabilities",xaxis_title="Mean predicted score",yaxis_title="Observed positive fraction")
    figures.update({"roc":roc_fig,"precision_recall":pr_fig,"calibration":calibration_fig})
    if code and code in codes:
        i=codes.index(code); row=matrix[i,:]; figures["disease_confusion"]=px.bar(pd.DataFrame([{"Predicted category":CLASS_NAMES[codes[j]],"Images":int(row[j])} for j in range(len(codes))]),x="Images",y="Predicted category",orientation="h",title=f"True {CLASS_NAMES[code]}: observed test outcomes")
    return figures


def build_dataset_demographic_figures(data_root: Path = DATA_ROOT) -> dict:
    """Dataset-level demographics from local HAM10000 metadata, never current history."""
    try:
        metadata=pd.read_csv(data_root/"HAM10000_metadata.csv")
    except (OSError,ValueError,KeyError) as exc:
        return {"reason":f"Local HAM10000 metadata unavailable: {exc}"}
    figures={}
    if "age" in metadata:
        age=pd.to_numeric(metadata["age"],errors="coerce")
        if age.notna().any():
            figures["dataset_age"]=px.histogram(pd.DataFrame({"Age (years)":age.dropna()}),x="Age (years)",nbins=24,title="HAM10000 dataset age distribution")
    if "sex" in metadata:
        sex=metadata["sex"].fillna("Unknown").astype(str).str.strip().replace("","Unknown").str.title()
        figures["dataset_sex"]=px.bar(sex.value_counts(dropna=False).rename_axis("Reported dataset sex").reset_index(name="Images"),x="Reported dataset sex",y="Images",title="HAM10000 dataset sex distribution")
    if "localization" in metadata:
        loc=metadata["localization"].fillna("Unknown").astype(str).str.strip().replace("","Unknown").str.lower()
        counts=loc.value_counts(dropna=False).rename_axis("Dataset anatomical location").reset_index(name="Images")
        figures["dataset_location"]=px.bar(counts,x="Images",y="Dataset anatomical location",orientation="h",title="HAM10000 dataset anatomical location")
    return figures or {"reason":"The local metadata contains no usable demographic columns."}
