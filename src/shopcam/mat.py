"""The printed measuring mat, and turning a photo of it into a true-scale top view.

The mat is a frame of 38 ArUco markers around a plain white field where the
part goes. Every marker corner is a known point in mm, so a photo gives a
homography from image pixels to mat millimetres. The same geometry prints on
Letter and A4; only the page margins differ.

Two layouts exist, told apart by their marker ids, so a photo of either works:

* v1: 16 mm markers on a 22 mm pitch, ids 0-37. Its top and bottom rows sit
  10.7 mm from a Letter page's edges, inside many printers' unprintable margin
  (about 12.7 mm), so those rows print clipped and the detector rejects them.
* v2: 15 mm markers on a 20 mm pitch, ids 50-87. At least 17.5 mm from every
  edge of Letter and A4.
* v3 (printed now): v2's geometry with ids 100-137, plus a grid of small dots
  (0.6 mm, 5 mm pitch) across the white field. A close-up of a small part that
  shows no markers is calibrated from the dots alone (`calibrate_dots`): the
  grid gives scale and perspective, though not where on the mat the photo is,
  so a close-up's coordinates are local to that photo.

Frame coordinates: mm, origin at the top-left corner of the first marker, x
right, y down (the way the page reads). A close-up's: mm, origin at the top-left
of the flattened area, axes along the dot grid, turned to match the photo.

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

DICT_ID = cv2.aruco.DICT_4X4_250  # nests 4X4_50 (v1) and 4X4_100 (v2): same first markers
PAPERS = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}
PX_PER_MM = 20  # flattened image resolution: 0.05 mm per pixel
MIN_MARKERS = 6
DOT_MM = 0.6     # dot diameter
MIN_DOTS = 20    # dots a close-up needs


@dataclass(frozen=True)
class Layout:
    version: int
    marker: float  # mm
    gap: float     # mm between markers
    nx: int        # markers across
    ny: int        # markers down
    first_id: int
    dots: float = 0.0  # dot grid pitch in the field, mm (0: no dots)

    @property
    def pitch(self) -> float:
        return self.marker + self.gap

    @property
    def frame(self) -> tuple[float, float]:
        return self.nx * self.pitch - self.gap, self.ny * self.pitch - self.gap

    @property
    def field(self) -> tuple[float, float, float, float]:
        """The white field inside the markers: x0, y0, x1, y1."""
        w, h = self.frame
        return self.pitch, self.pitch, w - self.pitch, h - self.pitch

    @property
    def bar(self) -> tuple[float, float, float, float]:
        """The 100 mm check bar: x, y, length, height."""
        return self.pitch + 8, self.frame[1] - self.pitch - 12, 100.0, 4.0

    @property
    def ids(self) -> range:
        return range(self.first_id, self.first_id + len(ring(self)))


LAYOUTS = {1: Layout(1, 16.0, 6.0, 9, 12, 0), 2: Layout(2, 15.0, 5.0, 9, 12, 50),
           3: Layout(3, 15.0, 5.0, 9, 12, 100, dots=5.0)}
LAYOUT = LAYOUTS[3]  # what `render` prints by default

# The current layout's numbers, for callers that don't deal with old mats.
MARKER, GAP, PITCH, NX, NY = LAYOUT.marker, LAYOUT.gap, LAYOUT.pitch, LAYOUT.nx, LAYOUT.ny
FRAME_W, FRAME_H = LAYOUT.frame
FIELD = LAYOUT.field
BAR = LAYOUT.bar


def layout_of(calib: dict | None) -> Layout:
    """The layout a saved calibration (calib.json) was made with. Old ones are v1."""
    return LAYOUTS[int((calib or {}).get("mat", 1))]


def ring(lay: Layout = LAYOUT) -> list[tuple[int, int]]:
    """Grid cells of the markers, clockwise from the top-left."""
    nx, ny = lay.nx, lay.ny
    top = [(c, 0) for c in range(nx)]
    right = [(nx - 1, r) for r in range(1, ny)]
    bottom = [(c, ny - 1) for c in range(nx - 2, -1, -1)]
    left = [(0, r) for r in range(ny - 2, 0, -1)]
    return top + right + bottom + left


def marker_corners(lay: Layout = LAYOUT) -> dict[int, np.ndarray]:
    """Marker id -> its 4 corners in mm (TL, TR, BR, BL), as ArUco reports them."""
    out = {}
    m = lay.marker
    for i, (c, r) in enumerate(ring(lay)):
        x, y = c * lay.pitch, r * lay.pitch
        out[lay.first_id + i] = np.array([[x, y], [x + m, y], [x + m, y + m], [x, y + m]], float)
    return out


def dot_centres(lay: Layout = LAYOUT) -> np.ndarray:
    """Centres (mm, frame coords) of the field's dots, clear of the title and the check bar."""
    if not lay.dots:
        return np.zeros((0, 2))
    fx0, fy0, fx1, fy1 = lay.field
    p, inset = lay.dots, lay.dots / 2
    xs = np.arange(fx0 + inset, fx1 - inset + 1e-6, p)
    ys = np.arange(fy0 + inset, fy1 - inset + 1e-6, p)
    ys = ys[(ys > fy0 + 21) & (ys < lay.bar[1] - 6)]  # title above, check bar and caption below
    return np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)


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


def render(paper: str = "letter", dpi: int = 600, lay: Layout = LAYOUT, dots: bool = True) -> Image.Image:
    """The mat as a 1-bit page image at `dpi`. `dots=False` leaves out the dot grid."""
    W, H = PAPERS[paper]
    px = dpi / 25.4
    img = Image.new("L", (round(W * px), round(H * px)), 255)
    d = ImageDraw.Draw(img)
    fw, fh = lay.frame
    ox, oy = (W - fw) / 2, (H - fh) / 2
    P = lambda x, y: (round((ox + x) * px), round((oy + y) * px))  # noqa: E731

    side = round(lay.marker * px)
    dic = _dictionary()
    for i, c in marker_corners(lay).items():
        m = cv2.aruco.generateImageMarker(dic, i, side, borderBits=1)
        img.paste(Image.fromarray(m), P(*c[0]))

    # 100 mm check bar, with 10 mm ticks above it
    bx, by, bl, bh = lay.bar
    d.rectangle([P(bx, by), P(bx + bl, by + bh)], fill=0)
    for k in range(11):
        tx = bx + 10 * k
        t = 3.0 if k % 5 == 0 else 1.8
        d.rectangle([P(tx - .1, by - t - .6), P(tx + .1, by - .6)], fill=0)
    small, big = _font(round(2.6 * px)), _font(round(3.4 * px))
    d.text(P(bx + bl + 3, by - .4), "100.0 mm", font=big, fill=0)
    d.text(P(bx, by + bh + 1.8), "Calipers across the black bar should read 100.0 mm. "
           "If not: shopcam mat-scale <reading>", font=small, fill=0)

    if dots:
        r = DOT_MM / 2
        for x, y in dot_centres(lay):
            d.ellipse([P(x - r, y - r), P(x + r, y + r)], fill=0)

    fx0, fy0, fx1, _ = lay.field
    d.text(P(fx0 + 8, fy0 + 7), "SHOPCAM MEASURING MAT", font=big, fill=0)
    d.text(P(fx0 + 8, fy0 + 12.5), f"v{lay.version} · {paper} · print at 100% / actual size, no scaling",
           font=small, fill=0)
    d.text(P(fx0 + 8, fy0 + 17), "Part in the white area · shoot from straight above · "
           + ("markers in view, or a close-up amid dots" if lay.dots else "keep markers visible"),
           font=small, fill=0)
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
    layout: Layout = LAYOUT
    mode: str = "mat"        # "mat": found by its markers; "dots": a close-up, found by the dot grid
    dots: int = 0            # dots used ("dots" mode)
    extent_mm: tuple[float, float] | None = None  # size of the flattened area ("dots" mode)
    lattice_mm: tuple[float, float, float, float] | None = None  # a dot's x, y, the pitch, the grid's turn (deg)

    @property
    def size_mm(self) -> tuple[float, float]:
        if self.extent_mm:
            return self.extent_mm
        fw, fh = self.layout.frame
        return fw * self.mat_scale, fh * self.mat_scale

    def to_json(self) -> dict:
        out = {
            "version": 1, "mat": self.layout.version, "mode": self.mode, "px_per_mm": PX_PER_MM,
            "frame_mm": list(self.size_mm),
            "field_mm": [v * self.mat_scale for v in self.layout.field], "markers": self.markers,
            "rms_mm": round(self.rms_mm, 4), "mat_scale": self.mat_scale,
            "camera": {"height_mm": round(self.height_mm, 1), "nadir_mm": [round(v, 2) for v in self.nadir_mm],
                       "tilt_deg": round(self.tilt_deg, 1)},
            "H": self.H.tolist(),
        }
        if self.mode == "dots":
            w, h = self.size_mm
            out["field_mm"] = [0.0, 0.0, round(w, 3), round(h, 3)]
            out["frame_mm"] = [round(w, 3), round(h, 3)]
            out["dots"] = self.dots
            out["lattice_mm"] = [round(v, 4) for v in self.lattice_mm]
        return out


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


def _pose(obj: np.ndarray, imp: np.ndarray, shape, focal35: float) -> tuple[float, tuple[float, float], float]:
    """Camera height above the mat, the point below it (mm), and its tilt (deg), from a planar fit."""
    h, w = shape[:2]
    f = focal35 / 43.27 * math.hypot(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    obj3 = np.c_[obj, np.zeros(len(obj))]
    ok, rvec, tvec = cv2.solvePnP(obj3, imp, K, None, flags=cv2.SOLVEPNP_IPPE)
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()  # camera centre in mat coords (z<0: above, since y is down)
    axis = R.T @ np.array([0, 0, 1.0])
    tilt = math.degrees(math.acos(min(1.0, abs(axis[2]))))
    return float(abs(C[2])), (float(C[0]), float(C[1])), tilt


def calibrate(img: np.ndarray, focal35: float = 26.0, mat_scale: float = 1.0) -> Calibration | None:
    """Find the mat in a BGR/gray image: by its markers, else (a close-up) by the dot grid.

    None if neither is visible enough.
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return _by_markers(gray, focal35, mat_scale) or calibrate_dots(gray, focal35, mat_scale)


def _by_markers(gray: np.ndarray, focal35: float, mat_scale: float) -> Calibration | None:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 7
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary(), params).detectMarkers(gray)
    if ids is None:
        return None
    # Which mat this is: the layout most of the found ids belong to.
    found = [int(i) for i in ids.ravel()]
    lay = max(LAYOUTS.values(), key=lambda L: sum(i in L.ids for i in found))
    known = marker_corners(lay)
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
    height, nadir, tilt = _pose(obj, imp, gray.shape, focal35)
    return Calibration(H=H, markers=int(keep.sum() // 4), rms_mm=rms, height_mm=height,
                       nadir_mm=nadir, tilt_deg=tilt, mat_scale=mat_scale, layout=lay)


# ---- close-ups: the dot grid -----------------------------------------------------

def find_dots(gray: np.ndarray) -> np.ndarray:
    """Centres (px) of small round dark blobs: the dot grid, plus whatever else looks like it."""
    h, w = gray.shape
    block = int(min(h, w) / 12) | 1
    bw = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (0, 0), 1.0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, block, 18)
    n, _, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
    bx, by, bw_, bh, area = st[1:].T
    fill = area / np.maximum(bw_ * bh, 1)
    aspect = bw_ / np.maximum(bh, 1)
    big = (min(h, w) / 15) ** 2
    ok = (area >= 9) & (area <= big) & (fill > 0.5) & (fill < 0.95) & (aspect > 0.5) & (aspect < 2.0)
    # inside the picture, not cut by its edge
    ok &= (bx > 0) & (by > 0) & (bx + bw_ < w) & (by + bh < h)
    idx = np.where(ok)[0]
    if not len(idx):
        return np.zeros((0, 2))
    # Printed dots are solid black: much darker than the paper's grain and shadows,
    # which pass the threshold above too. Keep the strong ones, of a like size.
    mean = cv2.blur(gray, (block, block))
    con = np.array([float(mean[int(cen[i + 1, 1]), int(cen[i + 1, 0])])
                    - float(gray[by[i]:by[i] + bh[i], bx[i]:bx[i] + bw_[i]].min()) for i in idx])
    strong = con >= max(40.0, 0.5 * np.percentile(con, 95))
    idx, con = idx[strong], con[strong]
    if len(idx):
        a = area[idx]
        med = np.median(a[con >= np.percentile(con, 50)])
        idx = idx[(a > med / 3) & (a < med * 3)]
    return cen[1:][idx]


def _grow(pts: np.ndarray, seed: int, nb: np.ndarray, pitch: float):
    """Fit the grid outwards from the 3x3 patch around pts[seed]. (indices, lattice keys, H) or None.

    The patch may miss up to 3 dots (under the part, or out of the picture).
    """
    p = pts[seed]
    v = pts[nb[seed]] - p
    L = np.hypot(*v.T)
    a = v[0]
    cos = (v @ a) / (L * L[0])
    ok = (np.abs(cos) < 0.35) & (L / L[0] > 0.7) & (L / L[0] < 1.4)
    if not ok.any():
        return None
    b = v[np.argmax(ok)]  # neighbours are sorted by distance: the nearest one ~90 deg from a
    idx, keys = [], []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            d = np.hypot(*(pts - (p + i * a + j * b)).T)
            k = int(np.argmin(d))
            if d[k] < 0.25 * L[0]:
                idx.append(k)
                keys.append((i, j))
    if len(idx) < 6:
        return None
    idx, keys = np.array(idx), np.array(keys, float)
    H, _ = cv2.findHomography(pts[idx], keys * pitch, 0)
    if H is None:
        return None
    for _ in range(60):
        q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2) / pitch
        k = np.round(q)
        r = np.hypot(*(q - k).T)
        # only extend next to what's already placed, where H is still trusted
        lo = keys.min(0) - 2
        span = (keys.max(0) - lo + 3).astype(int)
        placed = np.zeros(span[::-1], np.uint8)
        kk = (keys - lo).astype(int)
        placed[kk[:, 1], kk[:, 0]] = 1
        placed = cv2.dilate(placed, np.ones((5, 5), np.uint8))
        ki = (k - lo).astype(int)
        inside = (ki[:, 0] >= 0) & (ki[:, 1] >= 0) & (ki[:, 0] < span[0]) & (ki[:, 1] < span[1])
        near = np.zeros(len(pts), bool)
        near[inside] = placed[ki[inside, 1], ki[inside, 0]] > 0
        cand = np.where((r < 0.25) & near)[0]
        best = {}
        for c in cand:  # one dot per grid point: the closest
            t = (k[c, 0], k[c, 1])
            if t not in best or r[c] < r[best[t]]:
                best[t] = c
        new_idx = np.array(list(best.values()))
        if len(new_idx) <= len(idx):
            break
        idx, keys = new_idx, k[new_idx]
        H, _ = cv2.findHomography(pts[idx], keys * pitch, 0)
    return idx, keys, H


# The 8 ways to lay a square grid's axes down: rotations by 90 deg, and mirrored.
_SYMS = [np.array(m, float) for m in ([[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
                                      [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]])]


def calibrate_dots(img: np.ndarray, focal35: float = 26.0, mat_scale: float = 1.0,
                   lay: Layout = LAYOUT) -> Calibration | None:
    """Calibrate a close-up from the v3 dot grid alone. None if it isn't there."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if not lay.dots:
        return None
    pts = find_dots(gray)
    if not (MIN_DOTS <= len(pts) <= 4000):
        return None
    pitch = lay.dots * mat_scale
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1).astype(np.float32)
    np.fill_diagonal(d2, np.inf)
    nb = np.argsort(d2, 1)[:, :8]
    del d2
    # seeds: dots near the middle of the picture first
    h, w = gray.shape
    order = np.argsort(np.hypot(pts[:, 0] - w / 2, pts[:, 1] - h / 2))
    best = None
    for s in order[:40]:
        g = _grow(pts, int(s), nb, pitch)
        if g and (best is None or len(g[0]) > len(best[0])):
            best = g
            if len(g[0]) > 0.8 * len(pts):
                break
    if best is None or len(best[0]) < MIN_DOTS:
        return None
    idx, keys, _ = best
    imp = pts[idx].astype(np.float64)
    obj = keys * pitch
    # Turn the grid's axes to match the picture's (x right, y down), not mirrored.
    H0, _ = cv2.findHomography(imp, obj, 0)
    c = np.array([[[w / 2, h / 2]], [[w / 2 + 1, h / 2]], [[w / 2, h / 2 + 1]]])
    m = cv2.perspectiveTransform(c, H0).reshape(-1, 2)
    J = np.c_[m[1] - m[0], m[2] - m[0]]  # columns: where image x and y go
    M = max((S for S in _SYMS if np.linalg.det(S @ J) > 0), key=lambda S: np.trace(S @ J))
    obj = obj @ M.T
    # Drop anything off the fitted grid, then fit for good.
    _, mask = cv2.findHomography(imp, obj, cv2.RANSAC, 0.15 * pitch)
    keep = mask.ravel().astype(bool)
    if keep.sum() < MIN_DOTS:
        return None
    imp, obj = imp[keep], obj[keep]
    # Turn the frame the rest of the way, so the picture's x axis runs exactly along it: the
    # flattened view then looks like the photo, and the photo covers it edge to edge.
    Hg, _ = cv2.findHomography(imp, obj, 0)
    m = cv2.perspectiveTransform(c, Hg).reshape(-1, 2)
    t = math.atan2(*(m[1] - m[0])[::-1])
    R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])  # turns by -t
    grid0 = obj[0].copy()  # a dot, in grid-aligned mm
    obj = obj @ R.T
    corners = np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], float)
    Hf, _ = cv2.findHomography(imp, obj, 0)
    q = cv2.perspectiveTransform(corners, Hf).reshape(-1, 2)  # TL, TR, BR, BL of the photo
    # the largest upright rectangle inside the photo's (slightly perspective) outline
    lo = np.array([max(q[0, 0], q[3, 0]), max(q[0, 1], q[1, 1])]) + 0.3
    hi = np.array([min(q[1, 0], q[2, 0]), min(q[2, 1], q[3, 1])]) - 0.3
    if np.any(hi - lo < 5) or np.any(hi - lo > 400):
        return None
    obj = obj - lo
    H, _ = cv2.findHomography(imp, obj, 0)
    err = cv2.perspectiveTransform(imp.reshape(-1, 1, 2), H).reshape(-1, 2) - obj
    rms = float(np.sqrt((err ** 2).sum(1).mean()))
    if rms > 0.15 * mat_scale:
        return None
    height, nadir, tilt = _pose(obj, imp, gray.shape, focal35)
    p0 = R @ grid0 - lo
    return Calibration(H=H, markers=0, rms_mm=rms, height_mm=height, nadir_mm=nadir, tilt_deg=tilt,
                       mat_scale=mat_scale, layout=lay, mode="dots", dots=int(len(obj)),
                       extent_mm=(float(hi[0] - lo[0]), float(hi[1] - lo[1])),
                       lattice_mm=(float(p0[0]), float(p0[1]), float(pitch), float(-math.degrees(t))))


def _px_per_mm(H: np.ndarray, shape) -> float:
    """Photo pixels per mm of mat, at the middle of the photo."""
    h, w = shape[:2]
    c = np.array([[[w / 2, h / 2]], [[w / 2 + 1, h / 2]], [[w / 2, h / 2 + 1]]])
    m = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    return 1 / math.sqrt(abs(np.linalg.det(np.c_[m[1] - m[0], m[2] - m[0]])))


def flatten(img: np.ndarray, cal: Calibration) -> np.ndarray:
    """The true-scale top view of the whole frame (or a close-up's area) at PX_PER_MM."""
    S = np.diag([PX_PER_MM, PX_PER_MM, 1.0])
    w, h = cal.size_mm
    size = (round(w * PX_PER_MM), round(h * PX_PER_MM))
    # A close-up has more pixels per mm than the view: soften it first, so it shrinks without aliasing.
    src_ppm = _px_per_mm(cal.H, img.shape) if cal.mode == "dots" else 0
    if src_ppm > 1.5 * PX_PER_MM:
        img = cv2.GaussianBlur(img, (0, 0), 0.4 * src_ppm / PX_PER_MM)
    border = cv2.BORDER_REPLICATE if cal.mode == "dots" else cv2.BORDER_CONSTANT  # no white edge to find
    return cv2.warpPerspective(img, S @ cal.H, size, flags=cv2.INTER_CUBIC,
                               borderMode=border, borderValue=(255, 255, 255))


def lift(pt_mm, height: float, cam: dict) -> np.ndarray:
    """Where a point seen at `pt_mm` on the mat really is, if it sits `height` mm up."""
    p = np.asarray(pt_mm, float)
    if not height:
        return p
    D = cam["height_mm"]
    n = np.asarray(cam["nadir_mm"], float)
    return n + (p - n) * (D - height) / D
