"""Locally generated, numbered PDF and DOCX research reports."""
from __future__ import annotations

from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image as PdfImage, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from xml.sax.saxutils import escape

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score
from src.config import CLASS_CODES, CLASS_NAMES


def _charts(evaluation: dict, result: dict) -> list[tuple[str,bytes]]:
    """Render compact report figures from saved score and evaluation artifacts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outputs=[]
    probs=result.get("probabilities") or {}
    if len(probs)==7:
        fig,ax=plt.subplots(figsize=(8,3.2)); codes=list(CLASS_CODES)
        vals=[float(probs.get(c,0)) for c in codes]
        ax.barh([CLASS_NAMES[c] for c in codes][::-1],vals[::-1],color="#0D9488")
        ax.set_xlim(0,1); ax.set_xlabel("Model score"); ax.set_title("Current image · seven class scores"); fig.tight_layout()
        buf=BytesIO(); fig.savefig(buf,format="png",dpi=130); plt.close(fig); outputs.append(("Current image class scores",buf.getvalue()))
    if evaluation.get("available"):
        fig,ax=plt.subplots(figsize=(6.5,5.2)); matrix=evaluation["confusion_matrix"]
        im=ax.imshow(matrix,cmap="Blues"); ax.set_xticks(range(7),[CLASS_NAMES[c] for c in CLASS_CODES],rotation=55,ha="right",fontsize=7)
        ax.set_yticks(range(7),[CLASS_NAMES[c] for c in CLASS_CODES],fontsize=7)
        ax.set_xlabel("Predicted category"); ax.set_ylabel("True category"); ax.set_title("Saved held-out test confusion matrix"); fig.colorbar(im,ax=ax); fig.tight_layout()
        buf=BytesIO(); fig.savefig(buf,format="png",dpi=130); plt.close(fig); outputs.append(("Held-out test confusion matrix",buf.getvalue()))
        rep=evaluation["classification_report"]; vals=[[rep[c][m] for m in ("precision","recall","f1-score")] for c in CLASS_CODES]
        fig,ax=plt.subplots(figsize=(8,3.6)); x=np.arange(7); width=.23
        for i,(metric,color) in enumerate(zip(("precision","recall","f1-score"),("#103B51","#0D9488","#79B6C5"))):
            ax.bar(x+(i-1)*width,[row[i] for row in vals],width,label=metric,color=color)
        ax.set_xticks(x,[CLASS_NAMES[c] for c in CLASS_CODES],rotation=35,ha="right",fontsize=7); ax.set_ylim(0,1)
        ax.set_ylabel("Score"); ax.set_title("Saved held-out per-class metrics"); ax.legend(); fig.tight_layout()
        buf=BytesIO(); fig.savefig(buf,format="png",dpi=130); plt.close(fig); outputs.append(("Held-out test class metrics",buf.getvalue()))
        y_true=evaluation["y_true"]; scores=evaluation["scores"]
        fig,ax=plt.subplots(figsize=(6.5,4.6))
        for i,code in enumerate(CLASS_CODES):
            binary=(y_true==code).astype(int)
            if len(np.unique(binary))<2: continue
            fpr,tpr,_=roc_curve(binary,scores[:,i]); auc=roc_auc_score(binary,scores[:,i])
            ax.plot(fpr,tpr,label=f"{CLASS_NAMES[code]} ({auc:.2f})")
        ax.plot([0,1],[0,1],"--",color="gray"); ax.set(xlabel="False-positive rate",ylabel="True-positive rate",title="One-versus-rest ROC · saved held-out test predictions"); ax.legend(fontsize=6); fig.tight_layout()
        buf=BytesIO(); fig.savefig(buf,format="png",dpi=130); plt.close(fig); outputs.append(("One-versus-rest ROC curves",buf.getvalue()))
        fig,ax=plt.subplots(figsize=(6.5,4.6))
        for i,code in enumerate(CLASS_CODES):
            binary=(y_true==code).astype(int)
            if len(np.unique(binary))<2: continue
            precision,recall,_=precision_recall_curve(binary,scores[:,i]); ax.plot(recall,precision,label=CLASS_NAMES[code])
        ax.set(xlabel="Recall",ylabel="Precision",title="One-versus-rest precision-recall · saved test predictions"); ax.legend(fontsize=6); fig.tight_layout()
        buf=BytesIO(); fig.savefig(buf,format="png",dpi=130); plt.close(fig); outputs.append(("One-versus-rest precision-recall curves",buf.getvalue()))
        fig,ax=plt.subplots(figsize=(6.5,4.6))
        for i,code in enumerate(CLASS_CODES):
            binary=(y_true==code).astype(int)
            if len(np.unique(binary))<2: continue
            observed,predicted=calibration_curve(binary,scores[:,i],n_bins=10,strategy="quantile"); ax.plot(predicted,observed,"o-",label=CLASS_NAMES[code])
        ax.plot([0,1],[0,1],"--",color="gray"); ax.set(xlabel="Mean predicted score",ylabel="Observed positive fraction",title="One-versus-rest calibration · saved test probabilities"); ax.legend(fontsize=6); fig.tight_layout()
        buf=BytesIO(); fig.savefig(buf,format="png",dpi=130); plt.close(fig); outputs.append(("One-versus-rest calibration curves",buf.getvalue()))
    if evaluation.get("dataset_distribution"):
        fig,ax=plt.subplots(figsize=(8,3.4)); codes=list(CLASS_CODES)
        ax.barh([CLASS_NAMES[c] for c in codes][::-1],[evaluation["dataset_distribution"].get(c,0) for c in codes][::-1],color="#103B51")
        ax.set_xlabel("Images in saved dataset audit"); ax.set_title("HAM10000 dataset class distribution"); fig.tight_layout()
        buf=BytesIO(); fig.savefig(buf,format="png",dpi=130); plt.close(fig); outputs.append(("Dataset label distribution",buf.getvalue()))
    return outputs


def build_reports(*, exam: dict, evaluation: dict, knowledge: dict,
                  sections: list[dict], findings: list[dict], images: dict | None = None,
                  graph_explanations: dict | None = None) -> tuple[bytes,bytes]:
    """Build PDF and Word bytes, embedding examination images only when passed."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    result=exam.get("result") or {}; images=images or {}; charts=_charts(evaluation,result)
    graph_explanations=graph_explanations or {}
    chart_explanation_keys={
        "Current image · seven class scores":"current_scores",
        "Saved held-out test confusion matrix":"confusion",
        "Saved held-out per-class metrics":"per_class_metrics",
        "One-versus-rest ROC · saved held-out test predictions":"roc",
        "One-versus-rest precision-recall · saved test predictions":"precision_recall",
        "One-versus-rest calibration · saved test probabilities":"calibration",
        "HAM10000 dataset class distribution":"dataset_distribution",
    }
    # PDF
    buffer=BytesIO(); styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="DSBrand",parent=styles["Title"],textColor=colors.HexColor("#103B51"),alignment=TA_CENTER,spaceAfter=8))
    styles.add(ParagraphStyle(name="DSSection",parent=styles["Heading2"],textColor=colors.HexColor("#087E8B"),spaceBefore=10,spaceAfter=4))
    styles.add(ParagraphStyle(name="DSBullet",parent=styles["BodyText"],leftIndent=14,firstLineIndent=-8,leading=14,spaceAfter=3,fontSize=9))
    pdf=SimpleDocTemplate(buffer,pagesize=letter,rightMargin=.6*inch,leftMargin=.6*inch,topMargin=.65*inch,bottomMargin=.6*inch,title="DermaScan AI research report")
    def para(text,style="BodyText"):
        return Paragraph(escape(str(text)).replace("\n","<br/>"),styles[style])
    def footer(canvas,doc):
        canvas.saveState(); canvas.setFont("Helvetica",8); canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(.6*inch,.3*inch,"AI-generated research report · not a diagnostic certificate")
        canvas.drawRightString(7.9*inch,.3*inch,f"Page {doc.page}"); canvas.restoreState()
    story=[Spacer(1,1.0*inch),para("DermaScan AI", "DSBrand"),para("AI-generated research examination report","Heading2"),
           para("Educational and research use only · Not a clinical diagnosis or diagnostic certificate","Italic"),Spacer(1,.3*inch),
           para(f"Examination: {exam.get('examination_id','Unavailable')}"),para(f"Image: {exam.get('filename','Unavailable')}"),
           para(f"Selected model: {result.get('model_name','Unavailable')}"),PageBreak()]
    for section in sections:
        story.append(para(f"SECTION {section['number']} — {section['title']}","DSSection"))
        story.extend(para("• "+item,"DSBullet") for item in section.get("items",[]))
    story += [PageBreak(),para("Disease-specific and current-image graphs","DSSection")]
    for title,png in charts:
        story += [para(title,"Heading3"),PdfImage(BytesIO(png),width=6.7*inch,height=3.5*inch,kind="proportional")]
        key=chart_explanation_keys.get(title) or next((name for name,value in graph_explanations.items() if value.get("title")==title),None)
        if key:
            expl=graph_explanations[key]
            story.append(para(expl.get("simple_meaning","Descriptive graph; see data source and limitations.")))
            story.append(para("Data source: "+str(expl.get("data_source","Unavailable"))+" · Limitations: "+str(expl.get("limitations","Unavailable"))))
        story.append(Spacer(1,8))
    if images:
        story += [PageBreak(),para("Examination images (included with user consent)","DSSection")]
        for title,png in images.items():
            story += [para(title,"Heading3"),PdfImage(BytesIO(png),width=5.5*inch,height=4.1*inch,kind="proportional"),Spacer(1,8)]
    story += [PageBreak(),para("Educational references","DSSection")]
    for ref in knowledge.get("references",[]): story.append(para(f"{ref['title']} — {ref['publisher']} — {ref['url']} (checked {ref['checked_on']})","DSBullet"))
    story += [PageBreak(),para("Evidence register","DSSection")]
    rows=[["Finding","Value","Unit","Source","Type","Availability"]]
    for item in findings:
        rows.append([str(item.get("finding_id")),str(item.get("value"))[:140],str(item.get("unit")),str(item.get("source_module")),str(item.get("evidence_type")),str(item.get("data_availability"))])
    table=Table([[para(cell,"DSBullet") for cell in row] for row in rows],colWidths=[.95*inch,2.1*inch,.65*inch,1.0*inch,1.0*inch,1.0*inch],repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#103B51")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),.3,colors.HexColor("#CBD5E1")),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F4F8FA")]),("FONTSIZE",(0,0),(-1,-1),7)]))
    story.append(table); pdf.build(story,onFirstPage=footer,onLaterPages=footer)

    # DOCX
    doc=Document(); sec=doc.sections[0]; sec.top_margin=Inches(.65); sec.bottom_margin=Inches(.65)
    sec.left_margin=Inches(.75); sec.right_margin=Inches(.75)
    style=doc.styles["Normal"]; style.font.name="Aptos"; style.font.size=Pt(9)
    style.font.color.rgb=RGBColor(24,50,74)
    title=doc.add_heading("DermaScan AI",0); title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=doc.add_paragraph("AI-generated research examination report · Not a diagnostic certificate"); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=doc.add_paragraph(f"Examination {exam.get('examination_id','Unavailable')} · {exam.get('filename','Unavailable')}"); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()
    for section in sections:
        doc.add_heading(f"SECTION {section['number']} — {section['title']}",level=1)
        for item in section.get("items",[]): doc.add_paragraph(item,style="List Bullet")
    doc.add_page_break(); doc.add_heading("Disease-specific and current-image graphs",level=1)
    for heading,png in charts:
        doc.add_heading(heading,level=2); doc.add_picture(BytesIO(png),width=Inches(6.3))
        key=chart_explanation_keys.get(heading) or next((name for name,value in graph_explanations.items() if value.get("title")==heading),None)
        if key:
            expl=graph_explanations[key]
            doc.add_paragraph(expl.get("simple_meaning","Descriptive graph; see data source and limitations."))
            doc.add_paragraph("Data source: "+str(expl.get("data_source","Unavailable"))+" · Limitations: "+str(expl.get("limitations","Unavailable")))
    if images:
        doc.add_page_break(); doc.add_heading("Examination images (included with user consent)",level=1)
        for heading,png in images.items(): doc.add_heading(heading,level=2); doc.add_picture(BytesIO(png),width=Inches(5.8))
    doc.add_page_break(); doc.add_heading("Educational references",level=1)
    for ref in knowledge.get("references",[]): doc.add_paragraph(f"{ref['title']} — {ref['publisher']} — {ref['url']} (checked {ref['checked_on']})",style="List Bullet")
    doc.add_page_break(); doc.add_heading("Evidence register",level=1)
    table=doc.add_table(rows=1,cols=6); table.style="Light Shading Accent 1"
    for cell,value in zip(table.rows[0].cells,["Finding","Value","Unit","Source","Evidence type","Availability"]): cell.text=value
    for item in findings:
        cells=table.add_row().cells
        values=[item.get("finding_id"),str(item.get("value"))[:300],item.get("unit"),item.get("source_module"),item.get("evidence_type"),item.get("data_availability")]
        for cell,value in zip(cells,values): cell.text=str(value)
    footerp=sec.footer.paragraphs[0]; footerp.text="DermaScan AI · Research only · Not a diagnostic certificate · Page "
    field=OxmlElement("w:fldSimple"); field.set(qn("w:instr"),"PAGE"); footerp._p.append(field)
    for p in footerp.runs: p.font.size=Pt(8); p.font.color.rgb=RGBColor(100,116,139)
    doc_buffer=BytesIO(); doc.save(doc_buffer)
    return buffer.getvalue(),doc_buffer.getvalue()
