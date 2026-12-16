"""One-page PDF report."""

import io
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont, ImageOps

from components.inference import UNCERTAIN_BELOW
from src.utils.config import CLASS_NAMES


# Draw the report on a blank page and save it as PDF
def build_report(filename, original, overlay, result):
    """Return a one-page PDF with the images, result and scores."""
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)

    # Small helper to write text on the page
    def text(x, y, value, size=28, color="#1B2733"):
        draw.text((x, y), value, fill=color, font=ImageFont.load_default(size=size))

    text(80, 70, "OBEX analysis report", 52)
    text(80, 150, f"File: {str(filename)[:60]}")
    text(80, 192, f"Report created: {datetime.now():%Y-%m-%d %H:%M}")
    # Original scan and heatmap side by side
    for x, image, label in ((80, original, "Original MRI"), (640, overlay, "Grad-CAM overlay")):
        page.paste(ImageOps.pad(image.convert("RGB"), (520, 520), color="black"), (x, 260))
        text(x, 795, label, 26)
    text(80, 870, f"Result: {result['prediction']}", 40)
    text(80, 935, f"Top score: {result['top_score'] * 100:.2f}%")
    text(80, 977, f"Runner-up: {result['runner_up']} (margin {result['margin'] * 100:.2f} points)")
    if result["top_score"] < UNCERTAIN_BELOW:
        text(80, 1019, "Result uncertain: the top score is low.", color="#A15C00")
    text(80, 1090, "Scores by class", 34)
    # One score bar for each class
    for row, (name, value) in enumerate(zip(CLASS_NAMES, result["scores"])):
        y = 1155 + row * 62
        text(80, y, name)
        draw.rectangle((380, y, 380 + int(float(value) * 600), y + 30), fill="#3D6FD1")
        text(1010, y, f"{value * 100:.2f}%")
    text(80, 1630, "Educational research prototype. Not a medical diagnosis.", 24, "#5A6B7B")
    # Return the PDF as bytes for the download button
    buffer = io.BytesIO()
    page.save(buffer, format="PDF", resolution=150)
    return buffer.getvalue()
