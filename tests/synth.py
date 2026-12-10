"""Synthetic photos of the mat with a part of known size on it."""
import cv2
import numpy as np
from PIL import ImageDraw

from shopcam import mat

DPI = 600
PX = DPI / 25.4

# the part, in frame mm: a 60 x 35 plate with a 12 mm hole
PLATE = (50.0, 80.0, 60.0, 35.0)
HOLE = (80.0, 97.5, 6.0)


def page(paper="letter"):
    img = mat.render(paper, DPI).convert("L")
    W, H = mat.PAPERS[paper]
    ox, oy = (W - mat.FRAME_W) / 2, (H - mat.FRAME_H) / 2
    P = lambda x, y: ((ox + x) * PX, (oy + y) * PX)  # noqa: E731
    d = ImageDraw.Draw(img)
    x, y, w, h = PLATE
    d.rectangle([P(x, y), P(x + w, y + h)], fill=55)
    cx, cy, r = HOLE
    d.ellipse([P(cx - r, cy - r), P(cx + r, cy + r)], fill=250)
    return np.array(img), (ox, oy)


def photo(tilt=(0.06, -0.04), rot=4.0, fill=0.92, size=(3024, 4032), seed=0):
    """Page seen by a phone: rotated, a little perspective, blur and noise."""
    pg, _ = page()
    h, w = pg.shape
    pg = cv2.GaussianBlur(pg, (0, 0), PX / 12)  # anti-alias before shrinking
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    W, H = size
    s = min(W / w, H / h) * fill
    c = np.array([W / 2, H / 2])
    pts = (src - [w / 2, h / 2]) * s
    a = np.radians(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = pts @ R.T
    # perspective: pinch one side
    pts[:, 0] *= 1 + tilt[0] * np.sign(pts[:, 1])
    pts[:, 1] *= 1 + tilt[1] * np.sign(pts[:, 0])
    dst = np.float32(pts + c)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(pg, M, size, flags=cv2.INTER_AREA, borderValue=120)
    rng = np.random.default_rng(seed)
    out = cv2.GaussianBlur(out, (0, 0), 0.8).astype(np.float32) + rng.normal(0, 3, out.shape)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
