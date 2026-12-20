"""Hero background for index.html: a wall of stroke thumbnails (contact frame, left panel of clips/), blurred and
darkened, fading to black at the bottom -> hero_bg.jpg
  python outputs/supp_clusters/make_hero_bg.py [--page]
"""
import json
from pathlib import Path
import cv2
import numpy as np
D = Path(__file__).resolve().parent
s = (D / "data.js").read_text(); pts = json.loads(s[s.index("{"):s.rindex("}") + 1])["points"]
import sys
FULL = "--page" in sys.argv                     # whole-page background: denser tiles, no fade -> page_bg.jpg
C, R, TW, TH, G = (16, 9, 160, 200, 8) if FULL else (10, 5, 240, 300, 10)
rng = np.random.default_rng(4); pick = rng.choice(len(pts), C * R, replace=False)
W, H = C * TW + (C + 1) * G, R * TH + (R + 1) * G
wall = np.full((H, W, 3), 8, np.uint8)
for k, i in enumerate(pick):
    cap = cv2.VideoCapture(str(D / pts[i]["v"])); n = int(cap.get(7)); w = int(cap.get(3))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.47)); ok, im = cap.read(); cap.release()
    if not ok:
        continue
    im = im[:, :(w - 8) // 2]; h_, w_ = im.shape[:2]; sc = max(TW / w_, TH / h_)
    im = cv2.resize(im, (int(w_ * sc) + 1, int(h_ * sc) + 1), interpolation=cv2.INTER_AREA)
    y0, x0 = (im.shape[0] - TH) // 2, (im.shape[1] - TW) // 2
    x, y = G + (k % C) * (TW + G), G + (k // C) * (TH + G)
    wall[y:y + TH, x:x + TW] = im[y0:y0 + TH, x0:x0 + TW]
wall = cv2.GaussianBlur(wall, (0, 0), 9).astype(np.float32) * 0.42
if not FULL:
    fade = np.clip((np.linspace(0, 1, H) - 0.55) / 0.45, 0, 1)[:, None, None] ** 1.5  # bottom 45% fades to black
    wall = wall * (1 - fade)
out = cv2.resize(wall.clip(0, 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
name = "page_bg.jpg" if FULL else "hero_bg.jpg"
cv2.imwrite(str(D / name), out, [cv2.IMWRITE_JPEG_QUALITY, 80])
print(D / name, out.shape, (D / name).stat().st_size // 1024, "KB")
