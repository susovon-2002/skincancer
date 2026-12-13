"""Small reviewed translations for static interface and report labels."""
from __future__ import annotations

LANGUAGES = ("English", "Hindi", "Bengali")
_LABELS = {
    "English": {"home": "Home Dashboard", "examination": "New Research Examination", "history": "Patient-Reported History",
                "cases": "Research Case Records", "studio": "Digital Dermoscopy Studio", "differential": "Differential Classification",
                "review": "Dermatologist Review", "summary": "Examination summary", "classification": "AI classification and ranked alternatives",
                "geometry": "ABCDE and geometric measurements", "color_texture": "Color and texture intelligence",
                "explainability": "Explainable AI", "consensus": "Model consensus", "history_report": "Patient-reported history and longitudinal observations",
                "reliability": "Reliability, uncertainty, and guidance", "technical": "Technical appendix and reviewer notes",
                "disclaimer": "Research use only. Model output is not a diagnosis or a substitute for professional assessment."},
    "Hindi": {"home": "मुख्य डैशबोर्ड", "examination": "नया शोध परीक्षण", "history": "रोगी द्वारा बताई गई जानकारी",
              "cases": "शोध केस रिकॉर्ड", "studio": "डिजिटल डर्मोस्कोपी स्टूडियो", "differential": "विभेदक वर्गीकरण",
              "review": "चिकित्सक समीक्षा", "summary": "परीक्षण सारांश", "classification": "AI वर्गीकरण और क्रमबद्ध विकल्प",
              "geometry": "ABCDE और ज्यामितीय माप", "color_texture": "रंग और बनावट विश्लेषण", "explainability": "व्याख्येय AI",
              "consensus": "मॉडल सहमति", "history_report": "रोगी द्वारा बताई गई जानकारी और समय-क्रम अवलोकन",
              "reliability": "विश्वसनीयता, अनिश्चितता और मार्गदर्शन", "technical": "तकनीकी परिशिष्ट और समीक्षक टिप्पणियाँ",
              "disclaimer": "केवल शोध के लिए। मॉडल का परिणाम निदान नहीं है और पेशेवर चिकित्सा मूल्यांकन का विकल्प नहीं है।"},
    "Bengali": {"home": "প্রধান ড্যাশবোর্ড", "examination": "নতুন গবেষণা পরীক্ষা", "history": "রোগীর জানানো তথ্য",
                 "cases": "গবেষণা কেস রেকর্ড", "studio": "ডিজিটাল ডার্মোস্কোপি স্টুডিও", "differential": "বিকল্প শ্রেণিবিন্যাস",
                 "review": "চিকিৎসক পর্যালোচনা", "summary": "পরীক্ষার সারাংশ", "classification": "AI শ্রেণিবিন্যাস ও ক্রমানুসার বিকল্প",
                 "geometry": "ABCDE ও জ্যামিতিক পরিমাপ", "color_texture": "রং ও গঠন বিশ্লেষণ", "explainability": "ব্যাখ্যাযোগ্য AI",
                 "consensus": "মডেলগুলোর সম্মতি", "history_report": "রোগীর জানানো তথ্য ও সময়ক্রম পর্যবেক্ষণ",
                 "reliability": "নির্ভরযোগ্যতা, অনিশ্চয়তা ও নির্দেশনা", "technical": "প্রযুক্তিগত সংযোজন ও পর্যালোচকের নোট",
                 "disclaimer": "শুধুমাত্র গবেষণার জন্য। মডেলের ফল নির্ণয় নয় এবং পেশাদার চিকিৎসা মূল্যায়নের বিকল্প নয়।"},
}


def label(language: str, key: str) -> str:
    return _LABELS.get(language, _LABELS["English"]).get(key, _LABELS["English"].get(key, key))


def pdf_font(language: str) -> str | None:
    """Register a local Unicode font if present; return None when this host lacks one."""
    if language == "English": return "Helvetica"
    from pathlib import Path
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    fonts = [Path(r"C:\Windows\Fonts\Nirmala.ttf"), Path(r"C:\Windows\Fonts\NirmalaUI.ttf"), Path(r"C:\Windows\Fonts\Nirmala.ttc")]
    for font in fonts:
        if font.is_file():
            name = "DermaScanUnicode"
            try: pdfmetrics.getFont(name)
            except KeyError: pdfmetrics.registerFont(TTFont(name, str(font), subfontIndex=0))
            return name
    return None
