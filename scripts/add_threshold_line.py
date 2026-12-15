"""
Overlays a dotted threshold line at y=190 on the Detection Score panel
of 'detection figure.jpg' and saves as nwp_detection_figure.png.
"""

import pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IN_PATH  = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP/detection figure.jpg")
OUT_PATH = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures/nwp_detection_figure.png")

img = Image.open(IN_PATH).convert("RGB")
W, H = img.size  # 2140 x 1402
print(f"Image size: {W} x {H}")

# ── Detection Score panel bounds (pixels, estimated from image) ───────────────
# y-axis: 0 at bottom of panel, ~650 at top; ticks at 0, 200, 400, 600
PANEL_LEFT    = 165   # left edge of plot area
PANEL_RIGHT   = 2065  # right edge of plot area
Y_AXIS_BOTTOM = 634   # pixel row where Detection Score = 0 (found from blue baseline)
Y_AXIS_TOP    = 463   # pixel row where Detection Score ≈ 620 (found from curve peak)
Y_AXIS_MAX    = 620   # data value at top of panel

THRESHOLD = 190

# Map threshold value → pixel row (top-down, so invert)
frac      = THRESHOLD / Y_AXIS_MAX
y_pixel   = int(Y_AXIS_BOTTOM - frac * (Y_AXIS_BOTTOM - Y_AXIS_TOP))
print(f"Threshold y={THRESHOLD} → pixel row {y_pixel}")

# Draw dashed line — start at 230 to clear the "200" y-axis tick label
draw     = ImageDraw.Draw(img)
dash_len = 20
gap_len  = 12
color    = (218, 165, 32)  # goldenrod

x = 278
while x < PANEL_RIGHT:
    x_end = min(x + dash_len, PANEL_RIGHT)
    draw.line([(x, y_pixel), (x_end, y_pixel)], fill=color, width=4)
    x += dash_len + gap_len

# Label — larger font
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=36)
except Exception:
    font = ImageFont.load_default(size=36)
draw.text((PANEL_RIGHT - 320, y_pixel - 44), "threshold = 190",
          fill=color, font=font)

img.save(OUT_PATH, dpi=(300, 300))
print(f"Saved → {OUT_PATH}")
