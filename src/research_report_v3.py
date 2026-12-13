"""Dynamic, locally generated multipage research report; never a diagnostic certificate."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from io import BytesIO
import uuid

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart

from src.localization import LANGUAGES, label, pdf_font
from src.config import CLASS_NAMES, CLASS_CODES


def build_case_report(case_id: str, lesion_id: str, location: str, history: dict,
                      output: dict, quality: dict | None = None, morphology: dict | None = None,
                      color_texture: dict | None = None, consensus: dict | None = None,
                      review: dict | None = None, image_bytes: bytes | None = None,
                      image_consent: bool = False, heatmap_png: bytes | None = None,
                      language: str = "English") -> bytes:
    font = pdf_font(language)
    if font is None:
        language = "English"; font = "Helvetica"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="V3Title", parent=styles["Title"], fontName=font, textColor=colors.HexColor("#12304A"), alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="V3Head", parent=styles["Heading2"], fontName=font, textColor=colors.HexColor("#087E8B"), spaceBefore=6, spaceAfter=8))
    styles.add(ParagraphStyle(name="V3Body", parent=styles["BodyText"], fontName=font, leading=14, spaceAfter=5))
    styles.add(ParagraphStyle(name="V3Small", parent=styles["BodyText"], fontName=font, fontSize=8, leading=10, textColor=colors.HexColor("#566579")))
    report_id = f"DS-{uuid.uuid4().hex[:12].upper()}"
    story = []
    def p(value, style="V3Body"):
        return Paragraph(escape(str(value)).replace("\n", "<br/>"), styles[style])
    def heading(value): story.append(p(value, "V3Head"))
    def table(rows, widths=None):
        data = [[p(cell, "V3Small") for cell in row] for row in rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12304A")),
            ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#D5E2E9")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F4F8FA")]),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),6),
            ("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
        story.append(t)
    prob = output.get("probabilities", {})
    top = output.get("top_three", [])
    story += [p("DermaScan AI V3.0 Pro", "V3Title"),
              p("Explainable Dermatology Research and Intelligent Skin Lesion Analysis Platform", "V3Small"),
              Spacer(1, 12)]
    heading("1 · "+label(language,"summary"))
    table([["Field", "Recorded value"], ["Report ID", report_id], ["Examination ID", output.get("examination_id", "Session-only")],
           ["Anonymous case ID", case_id], ["Lesion ID", lesion_id], ["Generated UTC", datetime.now(timezone.utc).isoformat(timespec="seconds")],
           ["Location (reported)", location], ["Model", output.get("model_name", "Unavailable")],
           ["Model version", output.get("model_version", "Unavailable")], ["Inference time", f"{float(output.get('elapsed_seconds',0)):.2f} s"]],
          [2.0*inch, 4.8*inch])
    heading("2 · "+label(language,"classification"))
    story.append(p("Primary model output: {} ({}), score {:.1%}. This is a model score, not a personal disease probability.".format(
        output.get("predicted_name", "Unavailable"), str(output.get("predicted_code", "")).upper(), float(output.get("probability",0)))))
    table([["Category", "Abbreviation", "Model score"]] + [[CLASS_NAMES.get(c,c), c.upper(), f"{float(prob.get(c,0)):.3%}"] for c in CLASS_CODES],
          [3.6*inch, 1.0*inch, 2.2*inch])
    if top: story.append(p("Top-ranked categories: " + "; ".join(f"{x.get('name',x.get('code'))} ({float(x.get('probability',0)):.1%})" for x in top)))
    story.append(p("Alternative categories are model-ranked educational labels, not a clinician's differential diagnosis."))
    if image_bytes and image_consent:
        story.append(PageBreak()); heading("3 · Image acquisition and segmentation")
        story.append(p("The original image is included because separate image-inclusion consent was recorded."))
        try: story.append(Image(BytesIO(image_bytes), width=4.8*inch, height=4.0*inch, kind="proportional"))
        except Exception: story.append(p("Image embedding unavailable."))
    elif morphology:
        story.append(PageBreak()); heading("3 · Image acquisition and segmentation")
        story.append(p("Original image not embedded. The mask and descriptors are experimental and are not a verified lesion boundary."))
    if morphology:
        if story and not isinstance(story[-1], PageBreak): story.append(PageBreak())
        heading("4 · "+label(language,"geometry"))
        geom = morphology.get("descriptors", morphology)
        table([["Measurement", "Recorded value", "Unit / limitation"]] + [
            [str(k).replace("_"," "), str(v), "pixels or dimensionless; scale unavailable"]
            for k,v in list(geom.items())[:22]], [2.2*inch, 2.6*inch, 2.0*inch])
        story.append(p("Physical diameter is unavailable without reliable image calibration. Evolution requires dated images of the same lesion."))
    if color_texture:
        story.append(PageBreak()); heading("5 · "+label(language,"color_texture"))
        story.append(p(color_texture.get("scope_note", "Mathematical descriptors only.")))
        table([["Feature", "Value"]] + [[str(k), str(v)[:260]] for k,v in color_texture.items()
              if k not in {"rgb_histograms","hsv_histograms","lab_histograms","hog_visualization","sobel_visualization","canny_visualization","laplacian_visualization"}], [2.3*inch, 4.5*inch])
    if heatmap_png:
        story.append(PageBreak()); heading("6 · "+label(language,"explainability"))
        story.append(p("The following heatmap is an explanation visualization from a saved model. Highlighted regions do not prove a diagnosis or show a confirmed lesion boundary."))
        try: story.append(Image(BytesIO(heatmap_png), width=4.8*inch, height=4.0*inch, kind="proportional"))
        except Exception: story.append(p("Heatmap embedding unavailable."))
    if consensus:
        story.append(PageBreak()); heading("7 · "+label(language,"consensus"))
        story.append(p(f"Agreement summary: {consensus.get('agreement_count','Unavailable')} of {consensus.get('model_count','Unavailable')} models."))
        rows=[["Model","Prediction","Score","Seconds"]]
        for item in consensus.get("rows",[]): rows.append([item.get("model"),item.get("predicted_code"),f"{float(item.get('score',0)):.3f}",f"{float(item.get('seconds',0)):.2f}"])
        if len(rows)>1: table(rows,[2.1*inch,1.5*inch,1.5*inch,1.7*inch])
        story.append(p("Models may share training data and failure modes. Agreement is not independent clinical confirmation."))
    if history:
        story.append(PageBreak()); heading("8 · "+label(language,"history_report"))
        story.append(p("All entries below are reported by the user and were not input to the image classifier."))
        table([["Reported field","Response"]]+[[str(k).replace("_"," "),str(v)] for k,v in history.items()], [2.4*inch,4.4*inch])
        story.append(p("Longitudinal change is not inferred from one image. Differences across images can reflect acquisition conditions."))
    story.append(PageBreak()); heading("9 · "+label(language,"reliability"))
    unc=output.get("uncertainty_details",{})
    table([["Indicator","Value"],["Calibration",output.get("calibration_status","Unavailable")],
           ["Uncertainty flag", "Review suggested" if output.get("uncertain") else "No configured flag"],
           ["Maximum model score",f"{float(unc.get('max_probability',output.get('probability',0))):.3f}"],
           ["Top-two margin",f"{float(unc.get('top_two_margin',0)):.3f}"],
           ["Predictive entropy",f"{float(unc.get('entropy',0)):.3f}"],
           ["Image quality",(quality or {}).get("technical_status","Unavailable")],
           ["Existing test macro F1","0.545 (saved held-out test evaluation)"]], [2.6*inch,4.2*inch])
    story.append(p("Changing, bleeding, non-healing, symptomatic, or concerning lesions warrant assessment by a qualified professional. A benign model label does not rule out skin cancer."))
    story.append(PageBreak()); heading("10 · "+label(language,"technical"))
    story.append(p(f"Language requested: {language}. PDF font used: {font}."))
    story.append(p("HAM10000 image-level evaluation does not establish patient-level independence. The dataset lacks verified patient identifiers. Results may not generalize to other populations, devices, or acquisition conditions."))
    if review:
        table([["Reviewer field","Recorded value"]]+[[str(k),str(v)] for k,v in review.items()], [2.4*inch,4.4*inch])
    else: story.append(p("Independent reviewer notes: Unavailable; this report is not marked as reviewed."))
    from src.educational_content import EDUCATIONAL_REFERENCES
    heading("Educational references")
    for title,url in EDUCATIONAL_REFERENCES.items():
        story.append(p(f"{title}: {url}", "V3Small"))
    story.append(Spacer(1, 8)); story.append(p(label(language,"disclaimer")))
    story.append(p("No staging, prognosis, personalized treatment, or cancer-risk percentage is generated.", "V3Small"))

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=.62*inch, leftMargin=.62*inch,
        topMargin=.7*inch, bottomMargin=.58*inch, title="DermaScan AI V3.0 Pro Research Report", author="DermaScan AI")
    def footer(canvas, _doc):
        canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#DCE6EC")); canvas.line(.62*inch,.42*inch,7.88*inch,.42*inch)
        canvas.setFont("Helvetica",8); canvas.setFillColor(colors.HexColor("#566579"))
        canvas.drawString(.62*inch,.27*inch,"DermaScan AI · Research only · Not a diagnostic certificate")
        canvas.drawRightString(7.88*inch,.27*inch,f"{report_id} · Page {_doc.page}"); canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return buffer.getvalue()
