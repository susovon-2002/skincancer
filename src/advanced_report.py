"""In-memory, branded research report generation; images require explicit consent."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import uuid

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from src.config import CLASS_NAMES


def build_research_pdf(result: dict, model_name: str, validation_metrics: dict | None = None,
                       test_metrics: dict | None = None, image_bytes: bytes | None = None,
                       quality: dict | None = None, descriptors: dict | None = None,
                       heatmap_png: bytes | None = None) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=0.62*inch, leftMargin=0.62*inch,
                            topMargin=0.72*inch, bottomMargin=0.62*inch, title="DermaScan AI Research Analysis")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Brand", parent=styles["Title"], textColor=colors.HexColor("#12304A"),
                              alignment=TA_CENTER, spaceAfter=4))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], textColor=colors.HexColor("#087E8B"),
                              spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="Muted", parent=styles["BodyText"], textColor=colors.HexColor("#566579"), fontSize=8.5))
    def footer(canvas, _doc):
        canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#DCE6EC")); canvas.line(0.62*inch, 0.45*inch, 7.88*inch, 0.45*inch)
        canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#566579"))
        canvas.drawString(0.62*inch, 0.3*inch, "DermaScan AI · Local research analysis · Not a diagnostic report")
        canvas.drawRightString(7.88*inch, 0.3*inch, f"Page {_doc.page}"); canvas.restoreState()

    rid = str(uuid.uuid4())
    prob = result.get("probabilities", {})
    top = result.get("top_three", [])
    story = [Paragraph("DermaScan AI", styles["Brand"]),
             Paragraph("AI Research Analysis · Educational use only", styles["Muted"]), Spacer(1, 12),
             Paragraph("Prediction summary", styles["Section"])]
    summary = [["Report ID", rid], ["Generated (UTC)", datetime.now(timezone.utc).isoformat(timespec="seconds")],
               ["Model", model_name], ["Model version", str(result.get("model_version", "Unavailable"))],
               ["Predicted category", f"{result.get('predicted_name','Unavailable')} ({result.get('predicted_code','')})"],
               ["Model score", f"{float(result.get('probability',0)):.1%}"],
               ["Uncertainty heuristic", "Review" if result.get("uncertain") else "No flag"],
               ["Image quality status", (quality or result.get("quality",{})).get("technical_status", (quality or result.get("quality",{})).get("status","Unavailable"))],
               ["Inference time", f"{float(result.get('elapsed_seconds',0)):.2f} s"]]
    table = Table(summary, colWidths=[1.7*inch, 5.15*inch], repeatRows=0)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#EAF3F6")),
        ("TEXTCOLOR",(0,0),(-1,-1),colors.HexColor("#18324A")),("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#D5E2E9")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
    story.append(table)
    if image_bytes:
        try:
            img = Image(BytesIO(image_bytes), width=2.35*inch, height=2.0*inch, kind="proportional")
            story += [Spacer(1, 8), img]
        except Exception:
            story.append(Paragraph("Image preview could not be embedded; the prediction record remains available.", styles["Muted"]))
    if heatmap_png:
        try: story += [Spacer(1, 8), Image(BytesIO(heatmap_png), width=3.0*inch, height=2.2*inch, kind="proportional")]
        except Exception: pass
    story += [Paragraph("Seven-class model scores", styles["Section"])]
    rows = [["Class", "Abbreviation", "Model score"]]
    for code, value in prob.items(): rows.append([CLASS_NAMES.get(code, code), code, f"{float(value):.3%}"])
    rows.extend([["Top three", "", ""]] + [[item.get("name", item.get("code","")), item.get("code",""), f"{float(item.get('probability',0)):.3%}"] for item in top])
    ptable = Table(rows, colWidths=[3.7*inch, 1.25*inch, 1.9*inch], repeatRows=1)
    ptable.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12304A")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F4F8FA")]),
        ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#D5E2E9")),("FONTSIZE",(0,0),(-1,-1),8.5),
        ("ALIGN",(2,1),(2,-1),"RIGHT"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6)]))
    story.append(ptable)
    details = []
    if quality:
        details += [Paragraph("Image quality indicators", styles["Section"]),
                    Paragraph("Technical properties are heuristic and do not establish dermoscopic suitability.", styles["Muted"])]
        qrows = [[key.replace("_", " "), str(value)] for key, value in quality.items()
                 if isinstance(value, (int, float, str)) and key not in {"scope_note"}]
        if qrows: details.append(Table([["Indicator", "Measured value"]] + qrows[:16], colWidths=[3.2*inch,3.65*inch]))
    if descriptors:
        details += [Paragraph("Experimental lesion descriptors", styles["Section"]),
                    Paragraph("Segmentation can fail or select non-lesion structures; pixel descriptors are not medical measurements.", styles["Muted"])]
        drows = [[str(k).replace("_", " "), str(v)] for k, v in descriptors.items() if k not in {"lbp_uniform_histogram"}]
        if drows: details.append(Table([["Descriptor","Value"]]+drows[:20], colWidths=[3.2*inch,3.65*inch]))
    if validation_metrics:
        details += [Paragraph("Existing model evaluation context", styles["Section"]),
                    Paragraph("Validation results were used for model selection. Test metrics below come from the stored held-out evaluation and were not recomputed for this report.", styles["Muted"])]
        rows = [["Metric", "Value", "Partition"]]
        for key in ("macro_f1", "accuracy", "balanced_accuracy", "melanoma_sensitivity"):
            if key in validation_metrics: rows.append([key.replace("_", " ").title(), f"{float(validation_metrics[key]):.3f}", "Validation"])
        for key in ("accuracy", "macro_f1", "balanced_accuracy", "melanoma_sensitivity", "macro_roc_auc_ovr"):
            if test_metrics and key in test_metrics and test_metrics[key] is not None: rows.append([key.replace("_", " ").title(), f"{float(test_metrics[key]):.3f}", "Held-out test"])
        details.append(Table(rows, colWidths=[3.2*inch,1.3*inch,2.35*inch]))
    if details: story += [PageBreak()] + details
    story += [Spacer(1, 12), Paragraph("Interpretation and limitations", styles["Section"]),
              Paragraph("These are model outputs for research and education. A model score is not an individual's probability of disease. Image analysis, segmentation, ABCDE descriptors, and explanation heatmaps are experimental aids and do not establish a diagnosis, cancer risk, stage, prognosis, or treatment recommendation. The HAM10000 evaluation does not establish performance across all populations or imaging conditions. Consult a qualified dermatologist for medical assessment.", styles["BodyText"])]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
