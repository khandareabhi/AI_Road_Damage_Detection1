
import csv
import io

from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


def generate_csv(records):
    """Generate a CSV file from prediction records."""
    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Image Filename",
        "Damage Type",
        "Confidence",
        "Location",
        "Date",
        "Status"
    ])

    for record in records:
        confidence = record.get("confidence")

        if confidence is not None:
            try:
                confidence = float(confidence)
                if confidence <= 1:
                    confidence *= 100
                confidence = f"{confidence:.2f}%"
            except (TypeError, ValueError):
                pass

        writer.writerow([
            record.get("image_filename", ""),
            record.get("damage_type", ""),
            confidence if confidence is not None else "",
            record.get("location", ""),
            record.get("date", ""),
            record.get("status", "")
        ])

    return io.BytesIO(output.getvalue().encode("utf-8-sig"))


def generate_pdf(records, analytics):
    """Generate a PDF summary and prediction history."""
    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=30,
        leftMargin=30,
        topMargin=30,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph(
        "RoadGuard AI - Road Damage Detection Report",
        styles["Title"]
    ))

    story.append(Paragraph(
        "Generated: " + datetime.now().strftime("%d-%m-%Y %H:%M"),
        styles["Normal"]
    ))

    story.append(Spacer(1, 18))

    summary = [
        ["Metric", "Value"],
        ["Total Images", str(analytics["total_images"])],
        ["Images With Damage", str(analytics["damaged_images"])],
        ["Images Without Damage", str(analytics["no_damage_images"])],
        ["Total Detections", str(analytics["total_detections"])],
        [
            "Average Confidence",
            (
                f'{analytics["average_confidence"] * 100:.2f}%'
                if analytics["average_confidence"] is not None
                else "Unavailable"
            )
        ]
    ]

    summary_table = Table(summary, colWidths=[200, 150])

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 1), (-1, -1), "CENTER")
    ]))

    story.append(Paragraph("Analytics Summary", styles["Heading2"]))
    story.append(summary_table)
    story.append(Spacer(1, 20))

    story.append(Paragraph("Prediction History", styles["Heading2"]))

    table_data = [[
        "Image",
        "Damage Type",
        "Confidence",
        "Location",
        "Date",
        "Status"
    ]]

    for record in records:
        confidence = record.get("confidence")

        if confidence is not None:
            try:
                confidence = float(confidence)
                if confidence <= 1:
                    confidence *= 100
                confidence = f"{confidence:.2f}%"
            except (TypeError, ValueError):
                confidence = str(confidence)

        table_data.append([
            str(record.get("image_filename", ""))[:35],
            str(record.get("damage_type", ""))[:35],
            str(confidence if confidence is not None else ""),
            str(record.get("location", ""))[:25],
            str(record.get("date") or "Unavailable")[:19],
            str(record.get("status", ""))
        ])

    history_table = Table(
        table_data,
        repeatRows=1,
        colWidths=[125, 130, 75, 115, 125, 75]
    )

    history_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 8)
    ]))

    story.append(history_table)

    document.build(story)

    buffer.seek(0)
    return buffer
