"""Synthetic photos of the mat with a part of known size on it."""
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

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


# a small part for close-ups: a 12 x 8 plate with a 2.5 mm hole, among the dots
SMALL = (60.0, 120.0, 12.0, 8.0)
SMALL_HOLE = (64.0, 124.0, 1.25)


def small_page(paper="letter", shadow=False):
    img = mat.render(paper, DPI).convert("L")
    W, H = mat.PAPERS[paper]
    ox, oy = (W - mat.FRAME_W) / 2, (H - mat.FRAME_H) / 2
    P = lambda x, y: ((ox + x) * PX, (oy + y) * PX)  # noqa: E731
    x, y, w, h = SMALL
    if shadow:  # cast down-left by a light up-right: dark next to the part, fading out over ~2 mm
        sh = Image.new("L", img.size, 255)
        ImageDraw.Draw(sh).rectangle([P(x - 2.5, y + 0.5), P(x + w - 1, y + h + 2.5)], fill=80)
        sh = sh.filter(ImageFilter.GaussianBlur(0.8 * PX))
        img = ImageChops.darker(img, sh)
    d = ImageDraw.Draw(img)
    d.rectangle([P(x, y), P(x + w, y + h)], fill=55)
    cx, cy, r = SMALL_HOLE
    d.ellipse([P(cx - r, cy - r), P(cx + r, cy + r)], fill=250)
    return np.array(img), (ox, oy)


def closeup(center=(66.0, 124.0), width_mm=45.0, tilt=(0.04, -0.03), rot=7.0, size=(3024, 4032), seed=0,
            shadow=False):
    """A phone close-up around `center` (frame mm): no markers in view, only dots."""
    pg, (ox, oy) = small_page(shadow=shadow)
    W, H = size
    hw, hh = width_mm / 2, width_mm * H / W / 2
    cx, cy = (center[0] + ox) * PX, (center[1] + oy) * PX
    src = np.float32([[cx - hw * PX, cy - hh * PX], [cx + hw * PX, cy - hh * PX],
                      [cx + hw * PX, cy + hh * PX], [cx - hw * PX, cy + hh * PX]])
    pts = np.array([[-W / 2, -H / 2], [W / 2, -H / 2], [W / 2, H / 2], [-W / 2, H / 2]], float)
    a = np.radians(rot)
    pts = pts @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
    pts[:, 0] *= 1 + tilt[0] * np.sign(pts[:, 1])
    pts[:, 1] *= 1 + tilt[1] * np.sign(pts[:, 0])
    dst = np.float32(pts * 1.15 + [W / 2, H / 2])  # a little past the frame: the corners are cut off
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(pg, M, size, flags=cv2.INTER_CUBIC, borderValue=235)
    rng = np.random.default_rng(seed)
    out = cv2.GaussianBlur(out, (0, 0), 1.5).astype(np.float32) + rng.normal(0, 3, out.shape)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
