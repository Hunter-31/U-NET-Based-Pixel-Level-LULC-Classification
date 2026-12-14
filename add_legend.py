"""Add a colour index (colour -> land type) under a predicted mask image.

Usage: python add_legend.py INPUT_MASK.png OUTPUT.png
The mask itself is not changed: the index is a separate panel added below it.
"""
import sys

from PIL import Image, ImageDraw, ImageFont

LEGEND = [
    ("Urban land", (0, 255, 255)),
    ("Agriculture", (255, 255, 0)),
    ("Rangeland", (255, 0, 255)),
    ("Forest land", (0, 255, 0)),
    ("Water", (0, 0, 255)),
    ("Barren land", (255, 255, 255)),
    ("Unknown", (0, 0, 0)),
]

PANEL_BG = (248, 250, 252)
DIVIDER = (203, 213, 225)
SWATCH_EDGE = (100, 116, 139)
TEXT = (30, 41, 59)
TITLE = (15, 23, 42)


def load_font(size, bold=False):
    names = ("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def text_centered(draw, x, cy, text, font, fill):
    """Draw text starting at x, vertically centred on cy (aligned on capital-letter height)."""
    left, top, right, bottom = draw.textbbox((0, 0), "H", font=font)
    draw.text((x, cy - (top + bottom) / 2), text, font=font, fill=fill)


def add_legend(src, dst):
    mask = Image.open(src).convert("RGB")
    w, h = mask.size
    u = max(11, w // 55)              # base unit that scales with the image
    pad = int(u * 1.4)
    row_h = int(u * 2.6)
    sw = int(u * 1.4)                 # swatch size
    cols = 4 if w >= 800 else 2
    rows = -(-len(LEGEND) // cols)    # ceiling division
    title_h = int(u * 2.4)
    panel_h = pad + title_h + rows * row_h + pad

    out = Image.new("RGB", (w, h + panel_h), PANEL_BG)
    out.paste(mask, (0, 0))
    draw = ImageDraw.Draw(out)

    draw.rectangle([0, h, w, h + max(1, u // 8)], fill=DIVIDER)  # thin line under the image
    text_centered(draw, pad, h + pad + title_h / 2, "Colour index",
                  load_font(int(u * 1.15), bold=True), TITLE)

    font = load_font(u)
    col_w = (w - 2 * pad) // cols
    top = h + pad + title_h
    for i, (label, colour) in enumerate(LEGEND):
        r, c = divmod(i, cols)
        x = pad + c * col_w
        cy = top + r * row_h + row_h / 2
        draw.rounded_rectangle([x, cy - sw / 2, x + sw, cy + sw / 2],
                               radius=sw // 4, fill=colour,
                               outline=SWATCH_EDGE, width=max(1, u // 10))
        text_centered(draw, x + sw + int(u * 0.7), cy, label, font, TEXT)
    out.save(dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python add_legend.py INPUT_MASK.png OUTPUT.png")
    add_legend(sys.argv[1], sys.argv[2])
