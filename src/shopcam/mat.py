"""The printed measuring mat, and turning a photo of it into a true-scale top view.

The mat is a frame of 38 ArUco markers (16 mm, on a 22 mm pitch) around a plain
white field where the part goes. Every marker corner is a known point in mm,
so a photo gives a homography from image pixels to mat millimetres. The same
geometry prints on Letter and A4; only the page margins differ.

Frame coordinates: mm, origin at the top-left corner of marker 0, x right,
y down (the way the page reads).

Heights: a point h mm above the mat lands, in the flattened image, where its
camera ray meets the mat, i.e. pushed away from the point straight below the
camera ("nadir") by D/(D-h). `lift` undoes that, with the camera height D from
solvePnP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DICT_ID = cv2.aruco.DICT_4X4_50
MARKER = 16.0
GAP = 6.0
PITCH = MARKER + GAP
NX, NY = 9, 12
FRAME_W = NX * PITCH - GAP  # 192 mm
FRAME_H = NY * PITCH - GAP  # 258 mm
FIELD = (PITCH, PITCH, FRAME_W - PITCH, FRAME_H - PITCH)  # white field x0, y0, x1, y1
BAR = (PITCH + 8, FRAME_H - PITCH - 12, 100.0, 4.0)  # check bar x, y, length, height
PAPERS = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}
PX_PER_MM = 20  # flattened image resolution: 0.05 mm per pixel
MIN_MARKERS = 6


def ring() -> list[tuple[int, int]]:
    """Grid cells of the markers, clockwise from the top-left."""
    top = [(c, 0) for c in range(NX)]
    right = [(NX - 1, r) for r in range(1, NY)]
    bottom = [(c, NY - 1) for c in range(NX - 2, -1, -1)]
    left = [(0, r) for r in range(NY - 2, 0, -1)]
    return top + right + bottom + left


def marker_corners() -> dict[int, np.ndarray]:
    """Marker id -> its 4 corners in mm (TL, TR, BR, BL), as ArUco reports them."""
    out = {}
    for i, (c, r) in enumerate(ring()):
        x, y = c * PITCH, r * PITCH
        out[i] = np.array([[x, y], [x + MARKER, y], [x + MARKER, y + MARKER], [x, y + MARKER]], float)
    return out


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(DICT_ID)


# ---- printing ------------------------------------------------------------------

def _font(size_px: int):
    for name in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/System/Library/Fonts/Helvetica.ttc", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size_px)
        except OSError:
            continue
    return ImageFont.load_default(size=size_px)


def render(paper: str = "letter", dpi: int = 600) -> Image.Image:
    """The mat as a 1-bit page image at `dpi`."""
    W, H = PAPERS[paper]
    px = dpi / 25.4
    img = Image.new("L", (round(W * px), round(H * px)), 255)
    d = ImageDraw.Draw(img)
    ox, oy = (W - FRAME_W) / 2, (H - FRAME_H) / 2
    P = lambda x, y: (round((ox + x) * px), round((oy + y) * px))  # noqa: E731

    side = round(MARKER * px)
    dic = _dictionary()
    for i, c in marker_corners().items():
        m = cv2.aruco.generateImageMarker(dic, i, side, borderBits=1)
        img.paste(Image.fromarray(m), P(*c[0]))

    # 100 mm check bar, with 10 mm ticks above it
    bx, by, bl, bh = BAR
    d.rectangle([P(bx, by), P(bx + bl, by + bh)], fill=0)
    for k in range(11):
        tx = bx + 10 * k
        t = 3.0 if k % 5 == 0 else 1.8
        d.rectangle([P(tx - .1, by - t - .6), P(tx + .1, by - .6)], fill=0)
    small, big = _font(round(2.6 * px)), _font(round(3.4 * px))
    d.text(P(bx + bl + 3, by - .4), "100.0 mm", font=big, fill=0)
    d.text(P(bx, by + bh + 1.8), "Calipers across the black bar should read 100.0 mm. "
           "If not: shopcam mat-scale <reading>", font=small, fill=0)

    fx0, fy0, fx1, _ = FIELD
    d.text(P(fx0 + 8, fy0 + 7), "SHOPCAM MEASURING MAT", font=big, fill=0)
    d.text(P(fx0 + 8, fy0 + 12.5), f"v1 · {paper} · print at 100% / actual size, no scaling",
           font=small, fill=0)
    d.text(P(fx0 + 8, fy0 + 17), "Part in the white area · shoot from straight above · "
           "keep markers visible", font=small, fill=0)
    # corner ticks marking the clear area
    for (x, y, sx, sy) in ((fx0 + 3, fy0 + 3, 1, 1), (fx1 - 3, fy0 + 3, -1, 1)):
        d.rectangle([P(x, y), P(x + 6 * sx, y + .25)] if sx > 0 else [P(x + 6 * sx, y), P(x, y + .25)], fill=0)
        d.rectangle([P(x, y), P(x + .25, y + 6)] if sx > 0 else [P(x - .25, y), P(x, y + 6)], fill=0)
    return img.point(lambda v: 255 if v > 127 else 0).convert("1")


def save_pdf(path: str | Path, paper: str = "letter", dpi: int = 600) -> Path:
    path = Path(path)
    render(paper, dpi).save(path, "PDF", resolution=dpi, title=f"shopcam measuring mat ({paper})")
    return path


# ---- reading a photo -------------------------------------------------------------

@dataclass
class Calibration:
    H: np.ndarray            # image px -> mat mm
    markers: int
    rms_mm: float
    height_mm: float         # camera height above the mat
    nadir_mm: tuple[float, float]
    tilt_deg: float          # camera axis vs straight down
    mat_scale: float

    def to_json(self) -> dict:
        return {
            "version": 1, "px_per_mm": PX_PER_MM, "frame_mm": [FRAME_W * self.mat_scale, FRAME_H * self.mat_scale],
            "field_mm": [v * self.mat_scale for v in FIELD], "markers": self.markers,
            "rms_mm": round(self.rms_mm, 4), "mat_scale": self.mat_scale,
            "camera": {"height_mm": round(self.height_mm, 1), "nadir_mm": [round(v, 2) for v in self.nadir_mm],
                       "tilt_deg": round(self.tilt_deg, 1)},
            "H": self.H.tolist(),
        }


def focal_35mm(path: str | Path | None) -> float:
    """35 mm-equivalent focal length from EXIF; iPhone's main camera if unknown."""
    if path:
        try:
            exif = Image.open(path).getexif().get_ifd(0x8769)
            f = exif.get(0xA405)
            if f:
                return float(f)
        except Exception:
            pass
    return 26.0


def calibrate(img: np.ndarray, focal35: float = 26.0, mat_scale: float = 1.0) -> Calibration | None:
    """Find the mat in a BGR/gray image. None if too few markers are visible."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 7
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary(), params).detectMarkers(gray)
    if ids is None:
        return None
    known = marker_corners()
    obj, imp = [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in known:
            obj.append(known[int(i)] * mat_scale)
            imp.append(c.reshape(4, 2))
    if len(obj) < MIN_MARKERS:
        return None
    obj = np.concatenate(obj).astype(np.float64)
    imp = np.concatenate(imp).astype(np.float64)
    _, mask = cv2.findHomography(imp, obj, cv2.RANSAC, 0.5)
    keep = mask.ravel().astype(bool)
    if keep.sum() < 4 * MIN_MARKERS:
        return None
    obj, imp = obj[keep], imp[keep]
    H, _ = cv2.findHomography(imp, obj, 0)
    err = cv2.perspectiveTransform(imp.reshape(-1, 1, 2), H).reshape(-1, 2) - obj
    rms = float(np.sqrt((err ** 2).sum(1).mean()))

    h, w = gray.shape
    f = focal35 / 43.27 * math.hypot(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    obj3 = np.c_[obj, np.zeros(len(obj))]
    ok, rvec, tvec = cv2.solvePnP(obj3, imp, K, None, flags=cv2.SOLVEPNP_IPPE)
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()  # camera centre in mat coords (z<0: above, since y is down)
    axis = R.T @ np.array([0, 0, 1.0])
    tilt = math.degrees(math.acos(min(1.0, abs(axis[2]))))
    return Calibration(H=H, markers=int(keep.sum() // 4), rms_mm=rms, height_mm=float(abs(C[2])),
                       nadir_mm=(float(C[0]), float(C[1])), tilt_deg=tilt, mat_scale=mat_scale)


def flatten(img: np.ndarray, cal: Calibration) -> np.ndarray:
    """The true-scale top view of the whole frame at PX_PER_MM."""
    S = np.diag([PX_PER_MM, PX_PER_MM, 1.0])
    size = (round(FRAME_W * cal.mat_scale * PX_PER_MM), round(FRAME_H * cal.mat_scale * PX_PER_MM))
    return cv2.warpPerspective(img, S @ cal.H, size, flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def lift(pt_mm, height: float, cam: dict) -> np.ndarray:
    """Where a point seen at `pt_mm` on the mat really is, if it sits `height` mm up."""
    p = np.asarray(pt_mm, float)
    if not height:
        return p
    D = cam["height_mm"]
    n = np.asarray(cam["nadir_mm"], float)
    return n + (p - n) * (D - height) / D
