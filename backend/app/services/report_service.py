"""Professional PDF assessment report generation (ReportLab)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import NotFoundError
from app.models.assessment import Assessment
from app.models.report import Report
from app.services import assessment_service

logger = logging.getLogger(__name__)

NAVY = colors.HexColor("#0B1F3A")
NAVY_SOFT = colors.HexColor("#16294B")
SLATE = colors.HexColor("#475569")
LIGHT = colors.HexColor("#F1F5F9")
SEVERITY_COLORS = {
    "Low": colors.HexColor("#16A34A"),
    "Moderate": colors.HexColor("#F59E0B"),
    "High": colors.HexColor("#EA580C"),
    "Severe": colors.HexColor("#DC2626"),
}
DAMAGE_COLORS = {
    "no-damage": colors.HexColor("#16A34A"),
    "moderate-damage": colors.HexColor("#F59E0B"),
    "destroyed": colors.HexColor("#DC2626"),
}
DAMAGE_LABELS = {
    "no-damage": "No damage",
    "moderate-damage": "Moderate damage",
    "destroyed": "Destroyed",
}
DAMAGE_ORDER = ["no-damage", "moderate-damage", "destroyed"]


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=ss["Title"], fontSize=19, leading=23,
                                textColor=NAVY, spaceAfter=2, alignment=TA_CENTER),
        "subtitle": ParagraphStyle("subtitle", parent=ss["Normal"], fontSize=9.5, leading=13,
                                   textColor=SLATE, alignment=TA_CENTER, spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, leading=16,
                             textColor=NAVY, spaceBefore=11, spaceAfter=5),
        "body": ParagraphStyle("body", parent=ss["Normal"], fontSize=9.2, leading=13,
                               textColor=colors.HexColor("#1E293B")),
        "small": ParagraphStyle("small", parent=ss["Normal"], fontSize=7.8, leading=11,
                                textColor=SLATE),
        "cell": ParagraphStyle("cell", parent=ss["Normal"], fontSize=9, leading=12),
        "cellHead": ParagraphStyle("cellHead", parent=ss["Normal"], fontSize=9, leading=12,
                                   textColor=colors.white, fontName="Helvetica-Bold"),
    }


def _page(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 14 * mm, w, 14 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(18 * mm, h - 9 * mm, "FLOOD DAMAGE ASSESSMENT SYSTEM")
    canvas.setFont("Helvetica", 7.5)
    canvas.drawRightString(w - 18 * mm, h - 9 * mm,
                            "Preliminary AI-assisted decision support")
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, 13 * mm, w - 18 * mm, 13 * mm)
    canvas.setFillColor(SLATE)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(18 * mm, 9 * mm,
                      f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    canvas.drawRightString(w - 18 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _kv_table(rows: list[tuple[str, str]], st) -> Table:
    data = [[Paragraph(k, st["cell"]), Paragraph(v, st["cell"])] for k, v in rows]
    t = Table(data, colWidths=[58 * mm, 106 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _image(path: str | None, width_mm: float, max_height_mm: float = 78 * mm):
    """Embed an image in the PDF.

    The image is downscaled to at most 1 200 px and re-encoded as JPEG so that
    the generated report stays a reasonable size (the raw PNG artefacts are
    several megabytes each).
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        from PIL import Image as PILImage
        with PILImage.open(p) as im:
            iw, ih = im.size
    except Exception:
        return None
    if iw <= 0 or ih <= 0:
        return None

    max_w = width_mm * mm
    w = max_w
    h = ih * (max_w / iw)
    if h > max_height_mm * mm:
        h = max_height_mm * mm
        w = iw * (h / ih)

    try:
        import io

        from PIL import Image as PILImage

        with PILImage.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((1200, 1200), PILImage.LANCZOS)
            buffer = io.BytesIO()
            im.save(buffer, format="JPEG", quality=82, optimize=True)
        return RLImage(buffer, width=w, height=h)
    except Exception:
        return RLImage(str(p), width=w, height=h)


def _two_col(left, right, st):
    t = Table([[left, right]], colWidths=[82 * mm, 82 * mm])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _caption(text: str, st) -> Paragraph:
    return Paragraph(f"<b>{text}</b>", st["small"])


def build_report(assessment: Assessment) -> Path:
    """Render the PDF for an assessment and return the file path."""
    st = _styles()
    reports_dir = settings.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / f"{assessment.reference_code}.pdf"

    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=20 * mm, bottomMargin=18 * mm,
        title=f"Flood Damage Assessment - {assessment.reference_code}",
        author="AI-Based Flood Disaster Damage Assessment System",
        subject="Flood disaster damage assessment report",
    )

    stats = _json(assessment.statistics, {})
    recs = _json(assessment.recommendations, [])
    model_info = _json(assessment.model_info, {})

    story = []
    story.append(Paragraph("AI-Based Flood Disaster Damage Assessment", st["title"]))
    story.append(Paragraph(
        "Automated image analysis of flood-affected areas &mdash; "
        "segmentation, building detection and damage classification", st["subtitle"]))

    # ---- assessment metadata -------------------------------------------
    story.append(Paragraph("1. Assessment Summary", st["h2"]))
    sev = assessment.overall_severity or "N/A"
    rows = [
        ("Assessment ID", assessment.reference_code),
        ("Upload date", assessment.uploaded_at.strftime("%Y-%m-%d %H:%M UTC") if assessment.uploaded_at else "N/A"),
        ("Processed at", assessment.processed_at.strftime("%Y-%m-%d %H:%M UTC") if assessment.processed_at else "N/A"),
        ("Original filename", assessment.original_filename),
        ("Image dimensions", f"{assessment.image_width or '?'} x {assessment.image_height or '?'} px"),
        ("Overall damage severity", f"{sev}  (severity score {assessment.severity_score if assessment.severity_score is not None else 'n/a'}/100)"),
        ("Floodwater coverage", f"{assessment.flood_coverage_pct:.2f} %" if assessment.flood_coverage_pct is not None else "n/a"),
        ("Buildings detected", str(assessment.buildings_detected)),
        ("Buildings damaged", str(assessment.buildings_damaged)),
        ("Buildings destroyed", str(assessment.buildings_destroyed)),
        ("Model confidence", f"{assessment.model_confidence:.3f}" if assessment.model_confidence is not None else "n/a"),
    ]
    if assessment.latitude is not None and assessment.longitude is not None:
        rows.append(("Location", f"{assessment.latitude:.5f}, {assessment.longitude:.5f}"
                                + (f" ({assessment.location_label})" if assessment.location_label else "")))
    story.append(_kv_table(rows, st))
    story.append(Spacer(1, 6))

    if sev in SEVERITY_COLORS:
        badge = Table([[Paragraph(f"Overall severity: <b>{sev}</b>", st["cell"])]],
                      colWidths=[60 * mm])
        badge.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), SEVERITY_COLORS[sev]),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("BOX", (0, 0), (-1, -1), 0.5, SEVERITY_COLORS[sev]),
        ]))
        story.append(badge)

    # ---- imagery --------------------------------------------------------
    story.append(Paragraph("2. Visual Analysis", st["h2"]))
    orig = _image(assessment.image_path, 78)
    ann = _image(assessment.annotated_path, 78)
    if orig is not None or ann is not None:
        left = [orig, _caption("Original uploaded image", st)] if orig is not None else []
        right = [ann, _caption("AI annotated result", st)] if ann is not None else []
        story.append(_two_col(left or "", right or "", st))
    story.append(Spacer(1, 5))

    seg = _image(assessment.segmentation_path, 78)
    det = _image(assessment.detection_path, 78)
    if seg is not None or det is not None:
        left = [seg, _caption("Floodwater segmentation", st)] if seg is not None else []
        right = [det, _caption("Building detection &amp; damage classes", st)] if det is not None else []
        story.append(_two_col(left or "", right or "", st))
    story.append(Spacer(1, 5))

    heat = _image(assessment.heatmap_path, 78)
    if heat is not None:
        story.append(KeepTogether([heat, _caption("Damage severity heatmap", st)]))
    story.append(Spacer(1, 4))

    # ---- damage breakdown ----------------------------------------------
    story.append(Paragraph("3. Building Damage Breakdown", st["h2"]))
    breakdown = [
        (DAMAGE_LABELS[key],
         stats.get(key.replace("-", "_"), 0),
         DAMAGE_COLORS[key])
        for key in DAMAGE_ORDER
    ]
    total = stats.get("total_buildings", assessment.buildings_detected or 0)
    data = [[Paragraph("Damage category", st["cellHead"]),
             Paragraph("Buildings", st["cellHead"]),
             Paragraph("Share", st["cellHead"])]]
    for label, value, color in breakdown:
        share = f"{(value / total * 100):.1f} %" if total else "n/a"
        data.append([
            Paragraph(f'<font color="#{color.hexval()[2:]}"><b>{label}</b></font>', st["cell"]),
            str(value), share])
    data.append([
        Paragraph("<b>Total buildings detected</b>", st["cell"]),
        Paragraph(f"<b>{total}</b>", st["cell"]),
        Paragraph("<b>100 %</b>", st["cell"])])

    t = Table(data, colWidths=[80 * mm, 40 * mm, 40 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, -1), (-1, -1), LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)

    # ---- confidence -----------------------------------------------------
    story.append(Paragraph("4. Model Confidence and Uncertainty", st["h2"]))
    conf_rows = []
    for key, info in model_info.items():
        if isinstance(info, dict) and "evaluation" in info:
            ev = info["evaluation"]
            tm = ev.get("test_metrics", {})
            if "iou" in tm:
                conf_rows.append((info.get("name", key),
                                   f"IoU {tm.get('iou', 'n/a')}, Dice {tm.get('dice', 'n/a')}, "
                                   f"F1 {tm.get('f1', 'n/a')} (held-out test split)"))
            elif "mAP50" in ev.get("test_metrics", {}):
                m = ev["test_metrics"]
                conf_rows.append((info.get("name", key),
                                   f"mAP@50 {m.get('mAP50', 'n/a')}, "
                                   f"mAP@50:95 {m.get('mAP50_95', 'n/a')}, "
                                   f"P {m.get('precision', 'n/a')}, R {m.get('recall', 'n/a')}"))
            elif "accuracy" in tm:
                conf_rows.append((info.get("name", key),
                                   f"Accuracy {tm.get('accuracy', 'n/a')}, "
                                   f"macro F1 {tm.get('macro_f1', 'n/a')} "
                                   f"(held-out test split)"))
    if conf_rows:
        story.append(_kv_table(conf_rows, st))
        story.append(Spacer(1, 5))
    if assessment.uncertainty_note:
        story.append(Paragraph(f"<b>Uncertainty warning:</b> {assessment.uncertainty_note}", st["body"]))
    else:
        story.append(Paragraph(
            "No specific uncertainty warnings were raised for this scene. Confidence "
            "values are model outputs and should still be corroborated by ground "
            "verification.", st["body"]))

    # ---- recommendations -------------------------------------------------
    story.append(Paragraph("5. Preliminary Recommendations", st["h2"]))
    for i, rec in enumerate(recs, 1):
        story.append(Paragraph(f"{i}. {rec}", st["body"]))
        story.append(Spacer(1, 1.5))

    # ---- models & datasets ----------------------------------------------
    story.append(Paragraph("6. Models and Datasets Used", st["h2"]))
    model_rows = []
    for key, info in model_info.items():
        if not isinstance(info, dict):
            continue
        model_rows.append((info.get("name", key),
                           f"{info.get('task', '')} - {info.get('framework', '')}"))
    model_rows.append(("Floodwater segmentation training data",
                       "Sen1Floods11 hand-labelled flood subset (Sentinel-2 optical chips)"))
    model_rows.append(("Building detection &amp; damage training data",
                       "xBD / xView2 building damage assessment dataset"))
    story.append(_kv_table(model_rows, st))

    # ---- limitations -----------------------------------------------------
    story.append(Paragraph("7. Limitations and Disclaimer", st["h2"]))
    limitations = [
        "This report is produced by an automated computer-vision pipeline and is intended "
        "as preliminary decision support for disaster-management planning.",
        "The building damage categories are the original xBD labels "
        "(no damage / minor / major / destroyed) as predicted by a model; they have not "
        "been verified by a structural engineer or a field assessment.",
        "Floodwater coverage is a pixel-coverage ratio for the analysed image only. It is "
        "not converted to an area in square kilometres because the analysed imagery is "
        "not georeferenced.",
        "Model performance varies with image modality, resolution, lighting and sensor "
        "type. Scenes outside the training distribution (for example non-flood imagery) "
        "produce unreliable outputs and are flagged with an uncertainty warning.",
        "The system does not replace official damage assessment, and it must not be used "
        "as the sole basis for life-safety decisions.",
    ]
    for lim in limitations:
        story.append(Paragraph(f"&bull; {lim}", st["body"]))
        story.append(Spacer(1, 2))

    doc.build(story, onFirstPage=_page, onLaterPages=_page)
    logger.info("Report generated: %s", out)
    return out


def _json(value, default):
    if not value:
        return default
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default


def generate_and_store(db: Session, assessment: Assessment) -> Report:
    path = build_report(assessment)
    report = Report(
        assessment_id=assessment.id,
        filename=path.name,
        report_path=str(path),
        file_size_bytes=path.stat().st_size,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def get_report(db: Session, report_id: int) -> Report:
    report = db.get(Report, report_id)
    if report is None:
        raise NotFoundError(f"Report {report_id} was not found.")
    return report
