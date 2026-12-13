"""Local research report generation using ReportLab."""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import uuid


def create_pdf(prediction: dict, output: Path, image_path: Path | None = None, heatmap_path: Path | None = None) -> Path:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage, Table
        from reportlab.lib.styles import getSampleStyleSheet
    except ImportError as exc: raise RuntimeError("Install ReportLab to create PDF reports") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=letter)
    styles = getSampleStyleSheet(); story = [Paragraph("DermaScan AI — Research Report", styles["Title"]),
        Paragraph(f"Report ID: {uuid.uuid4()}", styles["Normal"]),
        Paragraph(f"Generated: {datetime.now(timezone.utc).isoformat()}", styles["Normal"]), Spacer(1, 14),
        Paragraph(f"Predicted category: {prediction.get('predicted_name', 'Unavailable')}", styles["Heading2"]),
        Paragraph(f"Model probability: {prediction.get('probability', 0):.1%}", styles["Normal"]),
        Paragraph(f"Uncertainty flag: {'Yes' if prediction.get('uncertain') else 'No'}", styles["Normal"]), Spacer(1, 10)]
    story.append(Table([["Class", "Probability"]] + [[k, f"{v:.1%}"] for k, v in prediction.get("probabilities", {}).items()]))
    if image_path and image_path.exists(): story += [Spacer(1, 10), PDFImage(str(image_path), width=220, height=180, kind="proportional")]
    if heatmap_path and heatmap_path.exists(): story += [Spacer(1, 10), PDFImage(str(heatmap_path), width=220, height=180, kind="proportional")]
    story += [Spacer(1, 12), Paragraph("Research and educational use only. This output is not a diagnosis and cannot replace assessment by a qualified dermatologist. HAM10000 does not represent every clinical population or imaging condition.", styles["BodyText"])]
    doc.build(story)
    return output
