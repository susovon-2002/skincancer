"""Classical feature-based model registry and validation-only selection."""
from __future__ import annotations
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.base import BaseEstimator, ClassifierMixin


class StringLabelXGBClassifier(ClassifierMixin, BaseEstimator):
    """Adapt arbitrary string diagnosis labels to XGBoost's integer-label API."""
    def __init__(self, n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8,
                 colsample_bytree=0.8, n_jobs=4, random_state=42):
        self.n_estimators=n_estimators; self.max_depth=max_depth; self.learning_rate=learning_rate
        self.subsample=subsample; self.colsample_bytree=colsample_bytree; self.n_jobs=n_jobs; self.random_state=random_state

    def fit(self, X, y, sample_weight=None):
        from xgboost import XGBClassifier
        self.classes_ = np.unique(y)
        mapping = {label: i for i, label in enumerate(self.classes_)}
        encoded = np.asarray([mapping[label] for label in y], dtype=np.int32)
        self.model_ = XGBClassifier(objective="multi:softprob", num_class=len(self.classes_),
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree, eval_metric="mlogloss",
            n_jobs=self.n_jobs, random_state=self.random_state)
        self.model_.fit(X, encoded, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.classes_[self.model_.predict(X).astype(int)]

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def model_registry(seed: int = 42) -> dict:
    models = {
        "svm_rbf": Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler()), ("model", SVC(C=3, kernel="rbf", probability=True, class_weight="balanced", random_state=seed))]),
        "random_forest": Pipeline([("impute", SimpleImputer()), ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=4, random_state=seed))]),
        "extra_trees": Pipeline([("impute", SimpleImputer()), ("model", ExtraTreesClassifier(n_estimators=300, class_weight="balanced", n_jobs=4, random_state=seed))]),
        "logistic_regression": Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))]),
    }
    try:
        models["xgboost"] = Pipeline([("impute", SimpleImputer()), ("model", StringLabelXGBClassifier(random_state=seed))])
    except ImportError:
        pass
    return models


def fit_and_select(X_train, y_train, X_val, y_val, groups=None) -> tuple[str, dict, dict]:
    scores = {}; fitted = {}
    for name, model in model_registry().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        scores[name] = {"macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
                        "balanced_accuracy": float(balanced_accuracy_score(y_val, pred))}
        fitted[name] = model
    best = max(scores, key=lambda n: (scores[n]["macro_f1"], scores[n]["balanced_accuracy"]))
    return best, fitted, scores
