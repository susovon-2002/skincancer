"""Offline, source-linked educational context for HAM10000 label groups.

The text describes categories in general. It is never used to alter model scores
or infer clinical features from an uploaded image.
"""
from __future__ import annotations

from copy import deepcopy

from src.config import CLASS_CODES, CLASS_NAMES

REVIEWED_ON = "2026-12-12"

_REFS = {
    "akiec": [
        {"title": "Actinic keratoses", "url": "https://dermnetnz.org/topics/actinic-keratosis", "publisher": "DermNet", "checked_on": REVIEWED_ON},
        {"title": "Dermoscopic features", "url": "https://dermnetnz.org/cme/dermoscopy-course/dermoscopic-features", "publisher": "DermNet", "checked_on": REVIEWED_ON},
    ],
    "bcc": [
        {"title": "Basal cell carcinoma", "url": "https://www.aad.org/public/diseases/skin-cancer/basal-cell-carcinoma", "publisher": "American Academy of Dermatology", "checked_on": REVIEWED_ON},
        {"title": "Skin cancer treatment (PDQ)", "url": "https://www.cancer.gov/types/skin/hp/skin-treatment-pdq", "publisher": "National Cancer Institute", "checked_on": REVIEWED_ON},
    ],
    "bkl": [
        {"title": "Common benign skin lesions", "url": "https://dermnetnz.org/topics/benign-skin-lesions", "publisher": "DermNet", "checked_on": REVIEWED_ON},
        {"title": "Seborrhoeic keratosis", "url": "https://dermnetnz.org/topics/seborrhoeic-keratosis", "publisher": "DermNet", "checked_on": REVIEWED_ON},
    ],
    "df": [
        {"title": "Dermatofibroma", "url": "https://dermnetnz.org/topics/dermatofibroma", "publisher": "DermNet", "checked_on": REVIEWED_ON},
    ],
    "mel": [
        {"title": "Melanoma symptoms", "url": "https://www.aad.org/public/diseases/skin-cancer/types/common/melanoma/symptoms", "publisher": "American Academy of Dermatology", "checked_on": REVIEWED_ON},
        {"title": "Melanoma diagnosis and treatment", "url": "https://www.cancer.gov/types/skin/patient/melanoma-treatment-pdq", "publisher": "National Cancer Institute", "checked_on": REVIEWED_ON},
    ],
    "nv": [
        {"title": "Melanocytic naevi (moles)", "url": "https://dermnetnz.org/topics/melanocytic-naevus", "publisher": "DermNet", "checked_on": REVIEWED_ON},
    ],
    "vasc": [
        {"title": "Vascular proliferations and abnormalities", "url": "https://dermnetnz.org/topics/vascular-proliferations-and-abnormalities-of-blood-vessels", "publisher": "DermNet", "checked_on": REVIEWED_ON},
        {"title": "Cherry angioma", "url": "https://dermnetnz.org/topics/cherry-angioma", "publisher": "DermNet", "checked_on": REVIEWED_ON},
    ],
}

_DATA = {
    "akiec": {
        "category": "Grouped keratinocytic lesions: actinic keratoses and intraepidermal carcinoma (including Bowen disease)",
        "dataset_grouping": "AKIEC is a combined HAM10000 label. It does not distinguish actinic keratosis from intraepidermal carcinoma and must not be interpreted as one specific diagnosis.",
        "definition": "Actinic keratosis is an atypical keratinocyte growth on chronically ultraviolet-damaged skin; intraepidermal carcinoma is a separate in-situ keratinocytic category. These distinct entities are grouped in this dataset label.",
        "simple_explanation": "The label covers a group of sun-damage-related keratinocyte lesions, including early abnormal growths. A model score cannot tell which grouped entity applies.",
        "origin": "Keratinocytes; actinic keratoses are associated with accumulated ultraviolet DNA damage.",
        "characteristics": ["May be flat or thickened", "Can be scaly, rough, or keratotic", "Color may vary"],
        "symptoms": ["May be asymptomatic", "Some lesions can feel tender or rough"],
        "risk_factors": ["Cumulative ultraviolet exposure", "Prior sun damage", "Immunosuppression can contribute"],
        "common_locations": ["Chronically sun-exposed face, ears, scalp, and backs of hands"],
        "lookalikes": ["Seborrhoeic keratosis", "Squamous cell carcinoma", "Other scaly or pigmented lesions"],
        "assessment": "A qualified clinician may examine the skin and use dermoscopy; biopsy can be considered when the diagnosis is uncertain or a more serious lesion must be excluded.",
        "general_treatment": "Options depend on the specific clinical diagnosis and extent; clinicians may consider lesion-directed or field treatments. No treatment is recommended by this application.",
        "prevention": "Sun protection can reduce additional ultraviolet exposure; it does not diagnose or remove an existing lesion.",
        "professional_assessment": "Professional review is appropriate for changing, thickened, tender, ulcerated, bleeding, or otherwise concerning areas.",
        "limitations": "This broad model label cannot distinguish its component diagnoses. Image features here do not establish histology or cancer status.",
    },
    "bcc": {
        "category": "Keratinocyte skin cancer",
        "dataset_grouping": "The HAM10000 BCC label is a dataset class, not a diagnosis for a new image.",
        "definition": "Basal cell carcinoma is a skin cancer arising from basal keratinocyte lineage.",
        "simple_explanation": "BCC is a common type of skin cancer. A model category score does not confirm that it is present.",
        "origin": "Basal keratinocyte lineage; ultraviolet exposure is an important general risk factor.",
        "characteristics": ["Appearance is variable", "May appear as a growth, patch, or sore that persists"],
        "symptoms": ["May bleed, crust, or fail to heal", "May be asymptomatic"],
        "risk_factors": ["Ultraviolet exposure", "Prior skin cancer", "Some individual and immune factors"],
        "common_locations": ["Often sun-exposed skin such as the head and neck; lesions can occur elsewhere"],
        "lookalikes": ["Benign keratoses", "Other keratinocyte cancers", "Melanoma and benign growths"],
        "assessment": "A clinician examines the spot; dermoscopy may help. Diagnosis is confirmed by appropriate tissue sampling and histopathology when indicated.",
        "general_treatment": "Clinician-selected options can include surgical approaches and other modalities depending on the confirmed lesion and patient context.",
        "prevention": "Reducing ultraviolet exposure and using sun-protective practices can lower exposure-related risk; this cannot exclude disease.",
        "professional_assessment": "A growing, bleeding, changing, crusting, or non-healing spot warrants professional assessment.",
        "limitations": "An image classifier cannot confirm tumor type, depth, stage, or treatment need.",
    },
    "bkl": {
        "category": "Grouped benign keratosis-like lesion appearances",
        "dataset_grouping": "BKL groups multiple benign-appearing entities in HAM10000, including seborrhoeic keratosis and solar lentigo-like lesions. It is not one specific disease.",
        "definition": "A dataset grouping for selected benign keratosis-like lesions rather than a single histopathologic diagnosis.",
        "simple_explanation": "The model associates the image with a group of benign-looking keratotic lesions; this does not prove the spot is benign.",
        "origin": "Varies across the grouped entities; may involve keratinocytes or other epidermal changes.",
        "characteristics": ["Can be flat or raised", "May be tan, brown, or otherwise pigmented", "Surface and border vary by entity"],
        "symptoms": ["Often asymptomatic; irritation or itch can occur in some lesions"],
        "risk_factors": ["Depend on the specific lesion represented; age and sun exposure are relevant to some members"],
        "common_locations": ["Vary by the specific grouped lesion"],
        "lookalikes": ["Melanoma", "Basal cell carcinoma", "Other pigmented or keratotic lesions"],
        "assessment": "Clinical examination and dermoscopy may be used; biopsy can be needed when a lesion is atypical or the diagnosis is uncertain.",
        "general_treatment": "No treatment is needed for some confirmed benign lesions; removal or other care depends on the specific diagnosis and symptoms.",
        "prevention": "No single prevention applies to all members of this grouped label; sun protection is relevant to some lesions.",
        "professional_assessment": "Assessment is appropriate for a new or changing lesion, or one that bleeds, crusts, hurts, or causes concern.",
        "limitations": "The class pools multiple entities and cannot establish benignity in an individual image.",
    },
    "df": {
        "category": "Benign fibrous skin nodule category",
        "dataset_grouping": "The DF label represents dermatofibroma-like examples in HAM10000; image classification is not confirmation.",
        "definition": "A dermatofibroma is a common benign fibrous nodule of the skin.",
        "simple_explanation": "Dermatofibroma is a benign fibrous skin growth, but this model label does not identify a real lesion with certainty.",
        "origin": "Fibroblast-rich fibrous tissue; exact cause can be unclear.",
        "characteristics": ["Often a firm papule or nodule", "Color can vary", "May dimple when pinched, a clinical sign not assessed by this image model"],
        "symptoms": ["Usually has no symptoms; tenderness or itch may occur"],
        "risk_factors": ["May follow minor trauma in some cases, but this is not consistent"],
        "common_locations": ["Often limbs, including lower legs; can occur elsewhere"],
        "lookalikes": ["Melanoma", "Dermatofibrosarcoma protuberans", "Other fibrous or pigmented nodules"],
        "assessment": "A clinician may examine the lesion and use dermoscopy; biopsy or excision can be considered if atypical or uncertain.",
        "general_treatment": "Many confirmed dermatofibromas need no treatment; removal may be considered by a clinician for symptoms or diagnostic reasons.",
        "prevention": "A general prevention method is not established.",
        "professional_assessment": "Assessment is appropriate when a nodule changes, ulcerates, grows, or is not typical.",
        "limitations": "Shape, color, and pixel measurements from one image cannot test firmness, mobility, or the dimple sign.",
    },
    "mel": {
        "category": "Malignant melanocytic tumor category",
        "dataset_grouping": "The MEL label is a dataset class; an image score cannot confirm or exclude melanoma.",
        "definition": "Melanoma is a malignant tumor arising from melanocytes.",
        "simple_explanation": "Melanoma is a serious skin cancer. This model only assigns a category score and cannot diagnose it.",
        "origin": "Melanocytes, the pigment-producing cells of the skin.",
        "characteristics": ["May be new or changing", "Appearance can vary, including color, shape, and surface"],
        "symptoms": ["May have no symptoms", "A changing, bleeding, itchy, or tender spot can require assessment"],
        "risk_factors": ["Ultraviolet exposure and sunburn history", "Personal or family history and other factors can matter"],
        "common_locations": ["Can occur anywhere on the skin; location patterns vary by individual and subtype"],
        "lookalikes": ["Melanocytic nevi", "Benign keratoses", "Pigmented BCC and other lesions"],
        "assessment": "A qualified clinician performs a skin examination and may use dermoscopy. Histopathologic examination of a biopsy is used for diagnosis; staging is outside this app.",
        "general_treatment": "Treatment is determined by qualified clinicians after diagnosis and depends on tumor characteristics and patient context.",
        "prevention": "Sun protection and skin awareness can reduce or support management of some risks but do not prevent every melanoma.",
        "professional_assessment": "Prompt professional assessment is appropriate for a new or changing spot or one that bleeds or otherwise concerns the person.",
        "limitations": "This application cannot diagnose, stage, measure Breslow depth, detect spread, or provide prognosis.",
    },
    "nv": {
        "category": "Benign melanocytic lesion category (moles)",
        "dataset_grouping": "The NV label covers melanocytic nevi in the dataset; it does not prove that a new image shows a benign mole.",
        "definition": "A melanocytic nevus is a common benign proliferation of pigment-producing melanocytes.",
        "simple_explanation": "NV means mole-like melanocytic lesion in the dataset. A high score cannot rule out cancer or confirm a mole.",
        "origin": "Melanocytes, with patterns depending on where nevus cells are located in the skin.",
        "characteristics": ["May be flat or raised", "Color and pattern vary with nevus type and skin tone"],
        "symptoms": ["Usually asymptomatic; change, itch, bleeding, or crusting merits assessment"],
        "risk_factors": ["Number and type of nevi, ultraviolet exposure, and personal or family history can be relevant"],
        "common_locations": ["Can occur on many body sites"],
        "lookalikes": ["Melanoma", "Pigmented BCC", "Benign keratoses and other pigmented lesions"],
        "assessment": "Clinical examination and dermoscopy are used; suspicious lesions may require biopsy and histopathology.",
        "general_treatment": "Typical confirmed nevi may not need treatment; removal is a clinician decision when there is a clinical reason.",
        "prevention": "Sun protection may reduce ultraviolet exposure but does not eliminate melanoma risk.",
        "professional_assessment": "A changing, new, bleeding, crusted, itchy, or distinctly different mole should be assessed.",
        "limitations": "A model's NV score is not reassurance and cannot assess lesion evolution from one image.",
    },
    "vasc": {
        "category": "Grouped vascular lesion appearances",
        "dataset_grouping": "VASC is a broad HAM10000 label for vascular-appearing lesions, not one specific vascular disease.",
        "definition": "Vascular skin lesions comprise multiple conditions involving blood vessels, from benign angiomas to other vascular abnormalities.",
        "simple_explanation": "The model sees visual patterns associated with a group of vascular lesions. It cannot identify a specific type from this score.",
        "origin": "Varies by entity and may involve blood vessel structure or endothelial cells.",
        "characteristics": ["Color may appear red, purple, or blue", "Appearance depends on the specific vascular entity"],
        "symptoms": ["Many are asymptomatic; bleeding, ulceration, pain, or rapid change needs assessment"],
        "risk_factors": ["Depend on the specific lesion; some are present from birth and others appear later"],
        "common_locations": ["Vary by the specific lesion"],
        "lookalikes": ["Pigmented lesions, melanoma, bruising, and other vascular conditions"],
        "assessment": "A clinician examines the lesion; dermoscopy can assist. Biopsy or other investigation may be selected when needed.",
        "general_treatment": "Care varies widely by confirmed vascular lesion and is selected by a qualified clinician.",
        "prevention": "No single prevention applies to the full grouped class.",
        "professional_assessment": "Seek assessment for a changing, bleeding, painful, ulcerated, or otherwise concerning lesion.",
        "limitations": "The class is heterogeneous; a color histogram or model score cannot determine vascular pathology.",
    },
}


def get_disease_knowledge(code: str) -> dict:
    """Return an isolated copy for a known class; reject unknown codes."""
    key = str(code).lower()
    if key not in CLASS_CODES:
        raise KeyError(f"Unknown HAM10000 class: {code}")
    return {"code": key, "abbreviation": key.upper(), "name": CLASS_NAMES[key],
            "full_medical_name": CLASS_NAMES[key], **deepcopy(_DATA[key]),
            "references": deepcopy(_REFS[key]), "reference_checked_on": REVIEWED_ON}


def all_disease_knowledge() -> dict[str, dict]:
    return {code: get_disease_knowledge(code) for code in CLASS_CODES}


DISEASE_KNOWLEDGE = all_disease_knowledge()
