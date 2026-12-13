"""Plain-language definitions for model evaluation metrics."""

METRIC_EXPLANATIONS = {
    "model_score": "The share of the model's output score assigned to this category for this image. It is not individual-image accuracy or a personal disease probability.",
    "accuracy": "The percentage of images in the saved held-out evaluation set whose predicted category matched the dataset label.",
    "precision": "Among held-out images predicted as this category, the fraction whose dataset label was this category.",
    "recall": "Among held-out images with this dataset label, the fraction the model correctly identified.",
    "f1": "A single held-out metric that balances precision and recall for this category; it is their harmonic mean.",
    "macro_f1": "The average F1 across the seven categories, giving each category equal weight regardless of its image count.",
    "balanced_accuracy": "The average recall across categories; each category contributes equally.",
    "specificity": "Among held-out images whose dataset label was not this category, the fraction the model did not label as this category.",
    "entropy": "A summary of how spread out the seven model scores are for this image. Higher entropy means the scores are less concentrated; this is not a clinical risk measure.",
    "margin": "The highest score minus the second-highest score for this image. A smaller difference means the two leading model categories are closer.",
    "uncertainty": "The application's existing configured rejection rule evaluated the current model scores. A rejection means this system declines a reliable label under that rule; no threshold is changed here.",
}


def explain_metric(key: str) -> str:
    return METRIC_EXPLANATIONS.get(key, "No plain-language definition is available for this metric.")
