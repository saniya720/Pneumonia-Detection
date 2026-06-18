"""
Build a PDF analysis report (ReportLab) from session result data and upload folder paths.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _safe_upload(upload_dir: Path, filename: str) -> Path | None:
    if not filename or "/" in filename or "\\" in filename or filename.strip() != filename:
        return None
    base = upload_dir.resolve()
    candidate = (base / filename).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    if candidate.is_file():
        return candidate
    return None


def _flowable_image(path: Path, max_w: float, max_h: float) -> RLImage:
    with PILImage.open(path) as im:
        w, h = im.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions")
    scale = min(max_w / float(w), max_h / float(h), 1.0)
    return RLImage(str(path), width=w * scale, height=h * scale)


def _plain_cell(value: object) -> str:
    """Single-line plain text for Table cells (ReportLab draws literals, not HTML)."""
    text = str(value) if value is not None else ""
    return text.replace("\r", " ").replace("\n", " ").strip()


def build_analysis_pdf(data: Dict[str, Any], upload_dir: Path) -> io.BytesIO:
    """Assemble a PDF into an in-memory buffer."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54,
    )
    styles = getSampleStyleSheet()
    story: List[Any] = []

    story.append(
        Paragraph(
            '<font color="#0e7490"><b>Chest X-Ray Analysis Report</b></font>',
            styles["Title"],
        )
    )
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(Paragraph(f"<i>Generated:</i> {escape(gen)}", styles["Normal"]))
    story.append(
        Paragraph(
            "<i>For educational use only. Not a medical device or diagnostic system.</i>",
            styles["Italic"],
        )
    )
    story.append(Spacer(1, 0.18 * inch))

    pred = _plain_cell(data.get("prediction", "—"))
    score = float(data.get("severity_score") or 0.0)
    sev = _plain_cell(data.get("severity_text", ""))
    story.append(Paragraph("<b>Summary</b>", styles["Heading2"]))
    summary_data = [
        ["Prediction", pred],
        ["Ensemble confidence (pneumonia)", f"{score:.4f} on 0-1 scale ({score * 100:.2f}%)"],
        ["Severity band", sev],
    ]
    t = Table(summary_data, colWidths=[2.2 * inch, 4.0 * inch])
    t.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#334155")),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 0.16 * inch))

    model_rows = data.get("model_rows") or []
    if model_rows:
        story.append(Paragraph("<b>Model scores</b>", styles["Heading2"]))
        hdr = ["Model", "Prediction", "Pneumonia score"]
        body = [
            [
                _plain_cell(r.get("name", "")),
                _plain_cell(r.get("label", "")),
                f"{float(r.get('probability', 0)):.4f}",
            ]
            for r in model_rows
        ]
        mt = Table([hdr] + body, colWidths=[2.4 * inch, 1.6 * inch, 2.2 * inch])
        mt.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7490")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(mt)
        story.append(Spacer(1, 0.18 * inch))

    img_name = data.get("image_filename")
    if not img_name:
        raise ValueError("Missing image_filename in result data")
    main_path = _safe_upload(upload_dir, str(img_name))
    if main_path is None:
        raise FileNotFoundError("Uploaded image not found or invalid path")

    story.append(Paragraph("<b>Uploaded image</b>", styles["Heading2"]))
    story.append(_flowable_image(main_path, max_w=4.5 * inch, max_h=3.4 * inch))
    story.append(Spacer(1, 0.14 * inch))

    gradcam = data.get("gradcam_rows") or []
    if gradcam:
        story.append(Paragraph("<b>Grad-CAM attention maps</b>", styles["Heading2"]))
        story.append(
            Paragraph(
                "Saliency overlays (yellow-red) show regions that increased each model's pneumonia score. "
                "Not a segmentation of infection.",
                styles["Italic"],
            )
        )
        story.append(Spacer(1, 0.08 * inch))
        for row in gradcam:
            fn = row.get("filename")
            label = escape(str(row.get("name", "Model")))
            if not fn:
                continue
            gp = _safe_upload(upload_dir, str(fn))
            if gp is None:
                continue
            story.append(Paragraph(f"<b>{label}</b>", styles["Normal"]))
            story.append(_flowable_image(gp, max_w=4.2 * inch, max_h=3.0 * inch))
            story.append(Spacer(1, 0.1 * inch))
    else:
        story.append(Paragraph("<b>Grad-CAM attention maps</b>", styles["Heading2"]))
        story.append(Paragraph("No Grad-CAM images were generated for this session.", styles["Normal"]))
        story.append(Spacer(1, 0.1 * inch))

    story.append(Paragraph("<b>AI recommendation</b>", styles["Heading2"]))
    main_r = escape(str(data.get("ai_recommendation_main", "")))
    detail_r = escape(str(data.get("ai_recommendation_detail", "")))
    story.append(Paragraph(f"<b>Recommendation:</b> {main_r}", styles["Normal"]))
    story.append(Spacer(1, 0.06 * inch))
    story.append(Paragraph(detail_r, styles["Normal"]))
    story.append(Spacer(1, 0.14 * inch))

    notes = (data.get("patient_notes") or "").strip()
    if notes:
        story.append(Paragraph("<b>Patient notes (context only)</b>", styles["Heading2"]))
        story.append(Paragraph(escape(notes).replace("\n", "<br/>"), styles["Normal"]))

    doc.build(story)
    buf.seek(0)
    return buf
