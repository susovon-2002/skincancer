"""Curated, offline educational content for the research assistant."""
FAQ = {
    "Study data": "The evaluation data contain dermoscopic images and seven diagnostic categories. They include repeated images of lesions and no verified patient identifiers, so lesion-level separation does not prove patient-level independence.",
    "Seven lesion categories": "The labels are akiec, bcc, bkl, df, mel, nv, and vasc. AKIEC combines actinic keratoses and intraepithelial carcinoma; each label is a dataset category, not a clinical conclusion for a new image.",
    "Macro F1-score": "Macro F1 computes F1 separately for each class and averages the seven values equally. It gives rare categories the same class-level weight as common categories.",
    "Balanced accuracy": "Balanced accuracy averages per-class recall. It helps show performance when classes have different numbers of images.",
    "Combined prediction": "A combined prediction uses stored outputs from more than one research component; this app only runs inference and does not update model weights.",
    "Grad-CAM": "Grad-CAM uses gradients in a convolutional model to highlight image regions that contributed to a selected class score. A heatmap is an explanation aid, not a lesion boundary or proof of model correctness.",
    "Model confidence": "The displayed value is a model score for its output classes. Even a calibrated score is not an individual patient's probability of disease or a clinical risk estimate.",
    "Image quality": "Brightness, contrast, sharpness, and artifact indicators describe technical image properties. They cannot establish that an image is dermoscopic or suitable for clinical assessment.",
    "ABCDE features": "Asymmetry, border, color, diameter, and evolution are educational concepts. This app can show experimental pixel descriptors when segmentation succeeds, but it has no validated cancer-risk score. Physical diameter requires a scale; evolution requires dated images of the same lesion.",
    "Project methodology": "The stored models were trained on the designated train partition, selected using validation results, and evaluated on a held-out test partition. The test partition must not be used to tune model or display settings.",
    "Model limitations": "The held-out data do not represent every population, camera, or clinical setting. The split groups lesions but cannot guarantee patient independence. This research application is not a medical device.",
    "Tree-based model": "A tree-based classifier combines decision rules learned from examples. The stored artifact is an existing model; this app only runs inference.",
    "Margin-based model": "A margin-based classifier separates examples using a decision boundary. This app does not fit or update the stored classifier.",
    "Image model architectures": "Several saved image models are available. Their internal architecture names are withheld from the application interface and do not establish clinical suitability.",
}

DIFFERENTIAL_CONTEXT = {
    "akiec": "This category groups actinic keratoses and intraepithelial carcinoma. The category combines distinct in-situ contexts and cannot be resolved from this model score alone.",
    "bcc": "Basal cell carcinoma is a keratinocyte skin cancer category. The AAD describes varied appearances; image-level similarity is not a diagnosis.",
    "bkl": "Benign keratosis-like lesions is a dataset grouping that includes more than one benign-appearing lesion type; the label is not a confirmed finding for a new image.",
    "df": "Dermatofibroma is a benign fibrous skin lesion category. A model score cannot establish a lesion's identity.",
    "mel": "Melanoma is a malignant melanocytic tumor category. Any changing, bleeding, or concerning lesion needs qualified professional assessment regardless of model output.",
    "nv": "Melanocytic nevi are commonly called moles. A model-ranked nevus label cannot rule out another diagnosis.",
    "vasc": "Vascular lesions is a broad dataset category covering vascular appearances; it does not specify a single clinical entity.",
}

EDUCATIONAL_REFERENCES = {
    "Original dataset publication": "https://www.nature.com/articles/sdata2018161",
    "AAD actinic keratosis overview": "https://www.aad.org/public/diseases/skin-cancer/actinic-keratosis-overview",
    "AAD basal cell carcinoma": "https://www.aad.org/public/diseases/skin-cancer/basal-cell-carcinoma",
    "AAD melanoma symptoms": "https://www.aad.org/public/diseases/skin-cancer/types/common/melanoma/symptoms",
}
