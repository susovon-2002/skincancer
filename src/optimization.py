"""Training-only grouped cross-validation search for an RBF SVM."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .config import ROOT, SPLIT_ROOT, RESULTS
from .training import _load_features


def optimize_svm(trials: int = 2) -> dict:
    try: import optuna
    except ImportError as exc: raise RuntimeError("Install Optuna from requirements.txt before running this search.") from exc
    train=pd.read_csv(SPLIT_ROOT/"train.csv")
    X=_load_features(train,ROOT/"features"/"handcrafted")
    y=train.dx.to_numpy(); groups=train.split_group.astype(str).to_numpy()
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    def objective(trial):
        model=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),
            ("model",SVC(C=trial.suggest_float("C",0.1,30,log=True),
                         gamma=trial.suggest_categorical("gamma",["scale","auto"]),
                         kernel="rbf",class_weight="balanced"))])
        scores=cross_val_score(model,X,y,groups=groups,cv=cv,scoring="f1_macro",n_jobs=1,error_score="raise")
        return float(scores.mean())
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective,n_trials=max(1,int(trials)))
    result={"model":"svm_rbf","selection_data":"training partition only, grouped 3-fold CV",
            "objective":"macro F1","best_score":study.best_value,"best_params":study.best_params,
            "trials":len(study.trials),"test_partition_used":False,"validation_partition_used":False}
    out=RESULTS/"metrics"; out.mkdir(parents=True,exist_ok=True)
    (out/"optimization.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
