"""Temperature scaling fit only on a validation partition."""
from __future__ import annotations
import numpy as np


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray, classes: tuple[str, ...], bounds=(0.05, 10.0)) -> float:
    """Fit one scalar temperature by minimizing validation negative log likelihood."""
    from scipy.optimize import minimize_scalar
    probs=np.asarray(probabilities,dtype=np.float64)
    labels=np.asarray(labels)
    if probs.ndim!=2 or probs.shape[1]!=len(classes): raise ValueError("Probability matrix does not match class order")
    targets=np.asarray([classes.index(str(label)) for label in labels],dtype=np.int64)
    logits=np.log(np.clip(probs,1e-9,1.0))
    def nll(temp):
        scaled=logits/temp
        scaled-=scaled.max(axis=1,keepdims=True)
        exp=np.exp(scaled); normalized=exp/exp.sum(axis=1,keepdims=True)
        return float(-np.log(np.clip(normalized[np.arange(len(targets)),targets],1e-9,1)).mean())
    result=minimize_scalar(nll,bounds=bounds,method="bounded")
    return float(result.x)


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    probs=np.asarray(probabilities,dtype=np.float64)
    if temperature<=0: raise ValueError("Temperature must be positive")
    logits=np.log(np.clip(probs,1e-9,1.0))/temperature
    logits-=logits.max(axis=-1,keepdims=True)
    exp=np.exp(logits)
    return exp/exp.sum(axis=-1,keepdims=True)
