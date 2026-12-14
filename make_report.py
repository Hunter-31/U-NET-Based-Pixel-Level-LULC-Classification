"""Create a PDF land cover report from a predicted mask.

Usage:
  python make_report.py --mask MASK.png --out REPORT.pdf [--original IMAGE.jpg] [--name NAME] [--date TEXT]

The class shares are counted from the exact class colours in the mask, so the mask must be
the plain predicted mask (without the colour index panel).
"""
import argparse
import io
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Flowable, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus import Image as RLImage

# Shown at the end of every report. Edit it if you retrain the model.
MODEL_NOTE = (
    "This report was produced automatically by a U-Net land cover model trained on the DeepGlobe "
    "dataset (mean IoU of about 0.58 on held-out test images, measured at half resolution). "
    "Rangeland and barren land are the least reliable classes. The percentages are pixel shares "
    "of the predicted mask and are indicative, not survey-grade. Images that differ from the "
    "training data (another zoom level or sensor, or low-altitude drone photos) can give less "
    "accurate results."
)

# index = class number used by the model
CLASSES = [
    dict(label="Urban land", rgb=(0, 255, 255),
         theory="Built-up areas such as towns, villages, buildings, roads and other human-made surfaces.",
         uses=["Urban planning, zoning analysis and tracking of settlement growth.",
               "Road and infrastructure planning around built-up regions.",
               "Estimating sealed surfaces for drainage and flood planning."]),
    dict(label="Agriculture", rgb=(255, 255, 0),
         theory="Cropland, paddy fields, orchards, plantations and other managed farmland.",
         uses=["Crop area estimation and seasonal farming insights.",
               "Irrigation and water-demand planning.",
               "Monitoring farmland loss or conversion over time."]),
    dict(label="Rangeland", rgb=(255, 0, 255),
         theory="Grass, shrub and pasture areas that are largely natural and used mainly for grazing.",
         uses=["Grazing management and pasture resource assessment.",
               "Monitoring ecosystem balance and habitat condition.",
               "Detecting degradation or conversion of open land."]),
    dict(label="Forest land", rgb=(0, 255, 0),
         theory="Areas dominated by trees, such as forests, woodland and dense tree cover.",
         uses=["Forest conservation planning and deforestation alerts.",
               "Habitat and biodiversity mapping.",
               "Baseline studies for carbon, watershed protection and soil conservation."]),
    dict(label="Water", rgb=(0, 0, 255),
         theory="Rivers, canals, lakes, ponds, reservoirs and coastal water.",
         uses=["Water-body monitoring and reservoir or canal management.",
               "Flood-risk screening and flood mapping.",
               "Tracking shoreline and river-course change."]),
    dict(label="Barren land", rgb=(255, 255, 255),
         theory="Bare soil, rock, sand, dry riverbeds and other areas with little or no vegetation.",
         uses=["Targeting land restoration and afforestation.",
               "Assessing soil degradation, erosion and desertification.",
               "Screening sites for development or solar installations."]),
    dict(label="Unknown", rgb=(0, 0, 0),
         theory="Pixels the model could not assign to a land cover class, for example cloud, shadow or unlabelled areas.",
         uses=["Treat this share as unclassified land.",
               "A large share suggests poor image quality; a clearer image is recommended."]),
]

# colour -> class index, same 3-bit trick the training code uses (R*4 + G*2 + B, each channel >= 128)
LUT = np.full(8, 6, dtype=np.uint8)
for idx, bits in enumerate((0b011, 0b110, 0b101, 0b010, 0b001, 0b111)):
    LUT[bits] = idx

INK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#64748B")
LINE = colors.HexColor("#CBD5E1")
HEAD_BG = colors.HexColor("#E2E8F0")
TRACK = colors.HexColor("#F1F5F9")


def class_shares(mask_path):
    m = np.asarray(Image.open(mask_path).convert("RGB"))
    code = ((m[..., 0] >= 128).astype(np.uint8) * 4
            + (m[..., 1] >= 128).astype(np.uint8) * 2
            + (m[..., 2] >= 128).astype(np.uint8))
    counts = np.bincount(LUT[code].ravel(), minlength=7).astype(float)
    return counts * 100.0 / max(counts.sum(), 1.0)


class Swatch(Flowable):
    def __init__(self, rgb, size=11):
        super().__init__()
        self.rgb, self.size = rgb, size

    def wrap(self, aw, ah):
        return self.size, self.size

    def draw(self):
        self.canv.setFillColorRGB(*[v / 255 for v in self.rgb])
        self.canv.setStrokeColor(MUTED)
        self.canv.setLineWidth(0.6)
        self.canv.roundRect(0, 0, self.size, self.size, 2, stroke=1, fill=1)


class Bar(Flowable):
    def __init__(self, percent, rgb, width=200, height=9):
        super().__init__()
        self.percent, self.rgb, self.width, self.height = percent, rgb, width, height

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setFillColor(TRACK)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.5)
        c.rect(0, 0, self.width, self.height, stroke=1, fill=1)
        filled = self.width * self.percent / 100.0
        if filled > 0:
            c.setFillColorRGB(*[v / 255 for v in self.rgb])
            c.setStrokeColor(MUTED)
            c.rect(0, 0, max(filled, 0.8), self.height, stroke=1, fill=1)


def prepared_image(path, box, is_mask=False, max_px=1100):
    """Return a reportlab image that fits inside box (points), keeping the aspect ratio."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_px, max_px), Image.NEAREST if is_mask else Image.LANCZOS)
    buf = io.BytesIO()
    if is_mask:
        im.save(buf, "PNG")
    else:
        im.save(buf, "JPEG", quality=85)
    buf.seek(0)
    scale = min(box[0] / im.width, box[1] / im.height)
    return RLImage(buf, width=im.width * scale, height=im.height * scale)


def build(args):
    shares = class_shares(args.mask)

    base = ParagraphStyle("base", fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK)
    title = ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=21, leading=26)
    h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=13, leading=17,
                        spaceBefore=16, spaceAfter=6)
    h3 = ParagraphStyle("h3", parent=base, fontName="Helvetica-Bold", fontSize=10.5, leading=14)
    small = ParagraphStyle("small", parent=base, fontSize=8.5, leading=12, textColor=MUTED)
    caption = ParagraphStyle("caption", parent=small, alignment=1)
    bullet = ParagraphStyle("bullet", parent=base, leftIndent=12, bulletIndent=2, spaceAfter=1)

    doc = SimpleDocTemplate(args.out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="Land Cover Analysis Report", author="Land cover classification")
    width = doc.width
    story = []

    # ---- header
    story.append(Paragraph("Land Cover Analysis Report", title))
    story.append(Spacer(1, 4))
    meta = []
    if args.name:
        meta.append(f"Source image: <b>{escape(args.name)}</b>")
    if args.date:
        meta.append(f"Uploaded: {escape(args.date)}")
    if meta:
        story.append(Paragraph("&nbsp;&nbsp;|&nbsp;&nbsp;".join(meta), small))
    story.append(Spacer(1, 4))
    line = Table([[""]], colWidths=[width], rowHeights=[2])
    line.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1.2, INK)]))
    story.append(line)
    story.append(Spacer(1, 8))

    # ---- summary sentence
    order = sorted(range(7), key=lambda i: -shares[i])
    top = [f"{CLASSES[i]['label']} ({shares[i]:.1f}%)" for i in order[:3] if shares[i] > 0]
    if top:
        story.append(Paragraph("The predicted scene is mainly " + ", ".join(top[:-1])
                               + (" and " if len(top) > 1 else "") + top[-1] + ".", base))
        story.append(Spacer(1, 10))

    # ---- original + predicted mask side by side
    box = (width / 2 - 10, 235)
    if args.original:
        left = prepared_image(args.original, box)
    else:
        left = Paragraph("Original image not available.", caption)
    right = prepared_image(args.mask, box, is_mask=True)
    images = Table([[left, right],
                    [Paragraph("Original image", caption), Paragraph("Predicted land cover mask", caption)]],
                   colWidths=[width / 2, width / 2])
    images.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                                ("TOPPADDING", (0, 1), (-1, 1), 4)]))
    story.append(images)

    # ---- percentages + colour index
    story.append(Paragraph("Land cover share and colour index", h2))
    rows = [[Paragraph("<b>Colour</b>", base), Paragraph("<b>Land cover class</b>", base),
             Paragraph("<b>Share</b>", base), ""]]
    for i, c in enumerate(CLASSES):
        rows.append([Swatch(c["rgb"]), Paragraph(c["label"], base),
                     Paragraph(f"{shares[i]:.1f}%", base),
                     Bar(shares[i], c["rgb"], width=width - 40 - 130 - 60 - 24)])
    table = Table(rows, colWidths=[40, 130, 60, width - 230], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (0, -1), 12),
    ]))
    story.append(table)

    # ---- theory and uses, for the classes that matter in this scene
    story.append(Paragraph("What this land cover can be used for", h2))
    shown = [i for i in order if shares[i] >= 5.0]
    for i in shown:
        c = CLASSES[i]
        head = Table([[Swatch(c["rgb"], 10), Paragraph(f"{c['label']} - {shares[i]:.1f}% of the scene", h3)]],
                     colWidths=[18, width - 18])
        head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        block = [head, Spacer(1, 3), Paragraph(c["theory"], base), Spacer(1, 3),
                 Paragraph("<b>Typical uses</b>", base)]
        block += [Paragraph(u, bullet, bulletText="\u2022") for u in c["uses"]]
        block.append(Spacer(1, 9))
        story.append(KeepTogether(block))
    if not shown:
        story.append(Paragraph("No single class covers 5% or more of this scene.", base))

    # ---- notes
    story.append(Paragraph("Notes and limitations", h2))
    story.append(Paragraph(MODEL_NOTE, small))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(d.leftMargin, 10 * mm, "Land Cover Analysis Report")
        canvas.drawRightString(d.leftMargin + d.width, 10 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--original")
    ap.add_argument("--name")
    ap.add_argument("--date")
    build(ap.parse_args())
