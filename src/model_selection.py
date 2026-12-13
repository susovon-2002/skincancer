"""Common validation metrics; always called with validation predictions, never test predictions."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score,recall_score,accuracy_score
from .config import CLASS_CODES


def validation_metrics(y_true, probabilities, class_order=CLASS_CODES) -> dict:
    probabilities=np.asarray(probabilities,dtype=np.float64)
    predicted=np.asarray(class_order)[probabilities.argmax(axis=1)]
    recall=recall_score(y_true,predicted,labels=list(class_order),average=None,zero_division=0)
    return {"accuracy":float(accuracy_score(y_true,predicted)),
            "macro_f1":float(f1_score(y_true,predicted,labels=list(class_order),average="macro",zero_division=0)),
            "balanced_accuracy":float(balanced_accuracy_score(y_true,predicted)),
            "melanoma_sensitivity":float(recall[list(class_order).index("mel")]),
            "per_class_recall":{label:float(score) for label,score in zip(class_order,recall)},
            "probability_rows_sum_to_one":bool(np.allclose(probabilities.sum(axis=1),1,atol=1e-5))}
