"""Transparent predictive uncertainty summaries; not clinical risk scores."""
from __future__ import annotations
import numpy as np


def summarize_uncertainty(probabilities, confidence_threshold: float = 0.55, margin_threshold: float = 0.15,
                          entropy_fraction: float = 0.82) -> dict:
    p=np.asarray(probabilities,dtype=np.float64)
    if p.ndim!=1 or len(p)!=7 or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-5):
        raise ValueError("Expected seven finite class probabilities summing to one")
    ordered=np.sort(p); max_probability=float(ordered[-1]); margin=float(ordered[-1]-ordered[-2])
    entropy=float(-(p*np.log(np.clip(p,1e-12,1))).sum()); normalized=entropy/np.log(7)
    reasons=[]
    if max_probability<confidence_threshold: reasons.append("low maximum probability")
    if margin<margin_threshold: reasons.append("small top-class margin")
    if normalized>entropy_fraction: reasons.append("high predictive entropy")
    return {"uncertain":bool(reasons),"reasons":reasons,"max_probability":max_probability,
            "top_two_margin":margin,"entropy":entropy,"normalized_entropy":normalized,
            "interpretation":"Model uncertainty heuristic; not a measure of disease risk."}
