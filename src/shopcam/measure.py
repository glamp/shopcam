"""Measuring on a flattened mat image (PX_PER_MM px per mm, origin = frame origin).

Everything in and out is in mm. Each tool takes the user's rough clicks and
refines them against the image edges, so a sloppy click still lands on the
edge to a fraction of a pixel:

  distance  two points; each end slides along the line to the strongest edge
  circle    centre + a point on the rim; rim found along 180 rays, circle fit
  outline   a point inside the part; the part's contour as a polygon

`value` turns a measurement into numbers, correcting for height above the mat.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .mat import FIELD, PX_PER_MM, lift

MIN_EDGE = 6.0  # grey levels per px: weaker than this is not an edge


def _sample(gray: np.ndarray, pts_mm: np.ndarray) -> np.ndarray:
    """Bilinear samples of the image at mm positions (any shape [..., 2])."""
    p = (np.asarray(pts_mm, np.float32) * PX_PER_MM).reshape(-1, 1, 2)
    v = cv2.remap(gray, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return v.reshape(np.asarray(pts_mm).shape[:-1]).astype(np.float32)


def _edge_along(gray, origin, u, lo, hi, step=1 / PX_PER_MM, width_mm=0.6, prefer=None):
    """Position s in [lo, hi] (mm along unit vector u from origin) of the strongest edge.

    Averages a few parallel lines `width_mm` wide. `prefer` picks the edge
    nearest that s among edges at least half as strong as the strongest.
    Returns (s, strength) or (None, strength).
    """
    s = np.arange(lo, hi + step / 2, step)
    n = np.array([-u[1], u[0]])
    offs = np.linspace(-width_mm / 2, width_mm / 2, 5)
    pts = origin + s[None, :, None] * u + offs[:, None, None] * n
    prof = _sample(gray, pts).mean(0)
    prof = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 1.2).ravel()
    g = np.abs(np.gradient(prof))
    if g.max() < MIN_EDGE:
        return None, float(g.max())
    if prefer is None:
        k = int(np.argmax(g))
    else:
        cand = np.where((g >= g.max() * 0.5) & (g >= np.roll(g, 1)) & (g >= np.roll(g, -1)))[0]
        k = int(cand[np.argmin(np.abs(s[cand] - prefer))])
    if 0 < k < len(g) - 1:  # parabolic sub-pixel peak
        a, b, c = g[k - 1], g[k], g[k + 1]
        den = a - 2 * b + c
        k = k + (0.5 * (a - c) / den if den else 0)
    return float(lo + k * step), float(g.max())


def distance(gray, p1, p2, snap: bool = True, search_mm: float = 1.5) -> dict:
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    d = p2 - p1
    L = float(np.hypot(*d))
    if L < 1e-6:
        raise ValueError("points coincide")
    u = d / L
    out, snapped = [p1, p2], [False, False]
    if snap:
        for i, (p, sign) in enumerate(((p1, 1), (p2, -1))):
            s, _ = _edge_along(gray, p, u * sign, -search_mm, search_mm, prefer=0.0)
            if s is not None:
                out[i] = p + u * sign * s
                snapped[i] = True
    return {"kind": "distance", "p1": out[0].round(4).tolist(), "p2": out[1].round(4).tolist(),
            "snapped": snapped}


def _fit_circle(pts: np.ndarray):
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = math.sqrt(c + cx ** 2 + cy ** 2)
    res = np.hypot(x - cx, y - cy) - r
    return np.array([cx, cy]), r, res


def circle(gray, center, rim, rays: int = 180) -> dict:
    c0 = np.asarray(center, float)
    r0 = float(np.hypot(*(np.asarray(rim, float) - c0)))
    if r0 < 0.3:
        raise ValueError("circle too small")
    edges = []
    for a in np.linspace(0, 2 * math.pi, rays, endpoint=False):
        u = np.array([math.cos(a), math.sin(a)])
        s, _ = _edge_along(gray, c0, u, r0 * 0.6, r0 * 1.4, prefer=r0)
        if s is not None:
            edges.append(c0 + u * s)
    if len(edges) < rays // 4:
        raise ValueError("no clear edge around that circle")
    pts = np.array(edges)
    for _ in range(3):  # drop outliers (glints, the part's other edges)
        c, r, res = _fit_circle(pts)
        mad = np.median(np.abs(res - np.median(res))) + 1e-6
        keep = np.abs(res) < max(3 * 1.4826 * mad, 0.02)
        if keep.all():
            break
        pts = pts[keep]
    c, r, res = _fit_circle(pts)
    return {"kind": "circle", "center": c.round(4).tolist(), "diameter": round(2 * r, 4),
            "rms": round(float(np.sqrt((res ** 2).mean())), 4), "edge_points": int(len(pts)),
            "coverage": round(len(pts) / rays, 2)}


def outline(gray, inside, tolerance_mm: float = 0.1, field=FIELD) -> dict:
    """Contour of the part containing `inside`: the region that differs from the white mat.

    `field` is the white field in mm (calib.json's field_mm).
    """
    fx0, fy0, fx1, fy1 = [v * PX_PER_MM for v in field]
    roi = gray[int(fy0):int(fy1), int(fx0):int(fx1)]
    blur = cv2.GaussianBlur(roi, (0, 0), 1.5)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = float(np.percentile(blur, 90))
    t = min(t, paper - 25)  # a mostly-empty field makes Otsu split paper noise
    mask = (blur < t).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels = cv2.connectedComponents(mask)
    ix = int(inside[0] * PX_PER_MM - fx0)
    iy = int(inside[1] * PX_PER_MM - fy0)
    if not (0 <= iy < labels.shape[0] and 0 <= ix < labels.shape[1]):
        raise ValueError("point is outside the white area of the mat")
    lab = labels[iy, ix]
    if lab == 0:  # clicked on a hole or just off the part: take the nearest blob
        ys, xs = np.nonzero(labels)
        if not len(xs):
            raise ValueError("didn't find a part on the mat")
        k = int(np.argmin((xs - ix) ** 2 + (ys - iy) ** 2))
        lab = labels[ys[k], xs[k]]
    part = (labels == lab).astype(np.uint8)
    cs, hier = cv2.findContours(part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = max(range(len(cs)), key=lambda i: cv2.contourArea(cs[i]))
    to_mm = lambda c: ((c.reshape(-1, 2) + [fx0, fy0] + 0.5) / PX_PER_MM)  # noqa: E731
    poly = cv2.approxPolyDP(cs[outer], tolerance_mm * PX_PER_MM, True)
    holes = [to_mm(cv2.approxPolyDP(cs[i], tolerance_mm * PX_PER_MM, True)).round(3).tolist()
             for i in range(len(cs)) if hier[0][i][3] == outer and cv2.contourArea(cs[i]) > 4 * PX_PER_MM ** 2]
    x, y, w, h = cv2.boundingRect(cs[outer])
    rect = cv2.minAreaRect(cs[outer])
    return {"kind": "outline", "points": to_mm(poly).round(3).tolist(), "holes": holes,
            "bbox": [round((x + fx0) / PX_PER_MM, 3), round((y + fy0) / PX_PER_MM, 3),
                     round(w / PX_PER_MM, 3), round(h / PX_PER_MM, 3)],
            "min_rect": {"w": round(max(rect[1]) / PX_PER_MM, 3), "h": round(min(rect[1]) / PX_PER_MM, 3),
                         "angle": round(rect[2], 2)}}


def value(m: dict, cam: dict) -> dict:
    """Numbers for a measurement, with points lifted to its height above the mat."""
    h = float(m.get("height") or 0)
    k = m["kind"]
    if k == "distance":
        a, b = lift(m["p1"], h, cam), lift(m["p2"], h, cam)
        return {"mm": round(float(np.hypot(*(b - a))), 3)}
    if k == "circle":
        D = cam["height_mm"]
        s = (D - h) / D if h else 1.0
        return {"diameter_mm": round(m["diameter"] * s, 3), "center_mm": lift(m["center"], h, cam).round(3).tolist()}
    if k == "outline":
        pts = np.array([lift(p, h, cam) for p in m["points"]])
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        D = cam["height_mm"]
        s = (D - h) / D if h else 1.0
        mr = m.get("min_rect")
        if not mr:  # edited by hand: from the points as they are now
            (_, (rw, rh), _) = cv2.minAreaRect(np.asarray(m["points"], np.float32))
            mr = {"w": max(rw, rh), "h": min(rw, rh)}
        out = {"width_mm": round(float(x1 - x0), 3), "height_mm": round(float(y1 - y0), 3),
               "min_rect_mm": [round(float(mr["w"]) * s, 3), round(float(mr["h"]) * s, 3)],
               "points": len(pts), "holes": len(m.get("holes", []))}
        if m.get("corner_radius") is not None:
            out["corner_radius_mm"] = round(m["corner_radius"] * s, 2)
        if (m.get("wall_mm") or 0) >= 0.5 and not h:
            out["raised"] = True  # a side wall shows: it's thick, and the top face reads a bit big
        return out
    if k == "angle":
        a, o, b = (np.asarray(m[p], float) for p in ("p1", "vertex", "p2"))
        v1, v2 = a - o, b - o
        ang = math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2))
        return {"deg": round(abs(ang), 2)}
    return {}


# ---- automatic: find every part on the mat, no clicks ---------------------------

from functools import lru_cache  # noqa: E402

from . import mat  # noqa: E402

EDGE_HI, EDGE_LO = 40.0, 12.0  # colour gradient (Lab, Sobel) that seeds / extends an edge
MIN_PART_MM2 = 25.0
MAX_WALL_MM = 6.0  # widest side wall we'll look for inside the silhouette
HOLE_DE = 10.0  # colour distance (see _de) under which a gap in the part is the mat showing through
DE_W = np.array([0.3, 1.5, 1.5], np.float32)  # Lab weights: lighting moves L, so trust colour more


@lru_cache(maxsize=4)
def _ink(shape: tuple[int, int], mat_scale: float, version: int = mat.LAYOUT.version) -> np.ndarray:
    """The mat's own printing (markers, text, scale bar), any paper size, grown by 1 mm.

    Not the dot grid: `remove_dots` paints that out instead.
    """
    H, W = shape
    lay = mat.LAYOUTS[version]
    fw, fh = lay.frame
    ink = np.zeros((H, W), np.uint8)
    for paper, (pw, ph) in mat.PAPERS.items():
        pg = np.array(mat.render(paper, PX_PER_MM * 25.4 / mat_scale, lay, dots=False).convert("L"))
        ox = round((pw - fw) / 2 * PX_PER_MM)
        oy = round((ph - fh) / 2 * PX_PER_MM)
        crop = pg[oy:oy + H, ox:ox + W] < 128
        ink[:crop.shape[0], :crop.shape[1]] |= crop.astype(np.uint8)
    return cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PX_PER_MM + 1,) * 2))


def dot_points(shape: tuple[int, int], calib: dict | None = None, lay: "mat.Layout" = mat.LAYOUT,
               mat_scale: float = 1.0) -> np.ndarray:
    """Where the dot grid's dots are in a flattened image (mm)."""
    if calib and calib.get("mode") == "dots":
        x, y, p, *turn = calib["lattice_mm"]
        a = math.radians(turn[0] if turn else 0.0)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])  # grid -> view
        H, W = shape[:2]
        corners = np.array([[0, 0], [W, 0], [W, H], [0, H]]) / PX_PER_MM - [x, y]
        g = corners @ R  # view -> grid (R is a rotation: inverse = transpose)
        i0, j0 = np.floor(g.min(0) / p) - 1
        i1, j1 = np.ceil(g.max(0) / p) + 1
        k = np.stack(np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)), -1).reshape(-1, 2) * p
        pts = k @ R.T + [x, y]
        inside = (pts[:, 0] > -1) & (pts[:, 1] > -1) & (pts[:, 0] < W / PX_PER_MM + 1) & (pts[:, 1] < H / PX_PER_MM + 1)
        return pts[inside]
    if calib:
        lay, mat_scale = mat.layout_of(calib), float(calib.get("mat_scale", 1.0))
    return mat.dot_centres(lay) * mat_scale


def remove_dots(bgr: np.ndarray, pts_mm: np.ndarray) -> np.ndarray:
    """The flattened image with the dot grid painted over in the paper's colour.

    Only small dark spots where a dot should be are painted, so a dot under a
    part, or the part's own edge next to one, is left alone.
    """
    if not len(pts_mm):
        return bgr
    H, W = bgr.shape[:2]
    expect = np.zeros((H, W), np.uint8)
    r = round((mat.DOT_MM / 2 + 0.35) * PX_PER_MM)
    for x, y in np.round(np.asarray(pts_mm) * PX_PER_MM).astype(int):
        if -r <= x < W + r and -r <= y < H + r:
            cv2.circle(expect, (int(x), int(y)), r, 1, -1)
    gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.5 * mat.DOT_MM * PX_PER_MM) | 1,) * 2)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k) > 25
    m = cv2.dilate((dark & (expect > 0)).astype(np.uint8), np.ones((5, 5), np.uint8))
    if not m.any():
        return bgr
    return cv2.inpaint(bgr, m, 3, cv2.INPAINT_TELEA)


def load_flat(path, calib: dict | None, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """A snap's flat.jpg, ready to measure on: the dot grid (if any) painted out."""
    img = cv2.imread(str(path), flags)
    if img is None:
        return None
    return remove_dots(img, dot_points(img.shape, calib))


def _edges(lab: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    g = np.zeros(lab.shape[:2], np.float32)
    for c in range(3):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)
        g = np.maximum(g, np.hypot(gx, gy))
    g[ignore > 0] = 0
    # Paper grain sets the floor: a close-up magnifies it to the strength of a weak edge,
    # and weak edges touching the part would then creep out across the paper.
    grain = float(np.median(g[ignore == 0])) if (ignore == 0).any() else 0.0
    lo = (g > max(EDGE_LO, 2.0 * grain)).astype(np.uint8)  # hysteresis: weak edges count if they touch a strong one
    n, lb = cv2.connectedComponents(lo)
    keep = np.zeros(n, bool)
    keep[np.unique(lb[g > EDGE_HI])] = True
    keep[0] = False
    return keep[lb].astype(np.uint8)


def _wall_widths(gray: np.ndarray, pts: np.ndarray, normals: np.ndarray, nadir=None) -> np.ndarray:
    """Width (mm) of a visible side wall just inside each silhouette point, else 0.

    A raised part seen a little from the side shows its wall on the camera's
    side: a band between the silhouette and the top face's edge. A wall can
    only be seen from outside it, so with `nadir` (the point under the camera,
    mm) only the sides that face it are looked at: for a part right under the
    camera, none are.
    """
    step = 1 / PX_PER_MM
    s = np.arange(0.0, MAX_WALL_MM, step)
    q = ((pts[:, None, :] + s[None, :, None] * normals[:, None, :]) * PX_PER_MM).astype(np.float32)
    prof = cv2.remap(gray, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=1.2, sigmaY=0.01)
    g = np.abs(np.gradient(prof, axis=1))
    paper = _sample(gray, pts - normals * 1.0)  # just outside the silhouette
    # normals point inward: a wall faces the camera where the camera is on its outer side
    faces = np.ones(len(pts), bool) if nadir is None else ((pts - np.asarray(nadir)) * normals).sum(1) > 0
    w = np.zeros(len(pts))
    first = int(1.0 / step)
    for i in range(len(pts)):
        if not faces[i]:
            continue
        e1 = int(np.argmax(g[i, :first]))  # the silhouette edge itself
        lo = e1 + int(0.4 / step)
        if lo >= len(s) - 1:
            continue
        e2 = lo + int(np.argmax(g[i, lo:]))
        if g[i, e2] < max(4.0, 0.5 * g[i, e1]):
            continue
        band = prof[i, e1 + 3:max(e1 + 4, e2 - 3)]
        face = prof[i, e2 + 3:e2 + 3 + int(1.0 / step)]
        # the face beyond must be the part: paper there is a hole near the edge, not a wall
        if len(face) > 5 and abs(face.mean() - band.mean()) > 25 and abs(face.mean() - paper[i]) > 25:
            w[i] = s[e2]
    # a real wall runs along the edge: take the running median over ~8 mm
    win = 8
    pad = np.r_[w[-win:], w, w[:win]]
    return np.array([np.median(pad[i:i + 2 * win + 1]) for i in range(len(w))])


SHADOW_CHROMA = 6.0   # a shadow is the paper's colour (Lab a/b distance under this)...
SHADOW_DARK = (0.25, 1.02)  # ...only darker (L as a share of the paper's)...
SHARP_EDGE = 60.0     # ...and soft: no edge this strong (Sobel on L, ~0.05 mm blur), which the part's own have
SHARP_GROW = 9        # px: a sharp edge, thickened so the flood can't slip through a gap in it


def _drop_shadows(bgr: np.ndarray, sil: np.ndarray, lab: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """The silhouette without the shadows the parts cast on the mat.

    Edges found shadows too, so a silhouette takes in the soft dark band
    beside a part. Flood in from the paper through pixels that look like
    shadow (paper-coloured, darker, no sharp edge nearby): the part's own
    edges are sharp and stop it. A part that would lose more than half its
    area is left as it was: likely a part much like the paper, not a shadow.
    """
    L = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32), (0, 0), 1.0)
    sharp = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)) > SHARP_EDGE
    sharp = cv2.dilate(sharp.astype(np.uint8), np.ones((SHARP_GROW, SHARP_GROW), np.uint8)) > 0
    chroma = np.hypot(lab[..., 1] - paper[1], lab[..., 2] - paper[2])
    dark = lab[..., 0] / max(float(paper[0]), 1.0)
    shade = (chroma < SHADOW_CHROMA) & (dark > SHADOW_DARK[0]) & (dark < SHADOW_DARK[1]) & ~sharp
    n, lb = cv2.connectedComponents(((sil == 0) | shade).astype(np.uint8), connectivity=4)
    outside = np.unique(lb[sil == 0])
    reached = np.isin(lb, outside[outside > 0]) & (sil > 0)
    out = sil.copy()
    ns, parts = cv2.connectedComponents(sil)
    for k in range(1, ns):
        mine = parts == k
        cut = reached & mine
        if cut.sum() < 0.5 * mine.sum():
            out[cut] = 0
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.5 * PX_PER_MM) | 1,) * 2))


def _contour_normals(c: np.ndarray, mask: np.ndarray) -> np.ndarray:
    d = np.roll(c, -3, 0) - np.roll(c, 3, 0)
    n = np.c_[-d[:, 1], d[:, 0]].astype(float)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    # point them inward
    probe = np.round((c + 4 * n)).astype(int)
    h, w = mask.shape
    probe[:, 0] = probe[:, 0].clip(0, w - 1)
    probe[:, 1] = probe[:, 1].clip(0, h - 1)
    inside = mask[probe[:, 1], probe[:, 0]] > 0
    if inside.mean() < 0.5:
        n = -n
    return n


def _smooth_closed(p: np.ndarray, k: int = 2) -> np.ndarray:
    """Running mean over 2k+1 neighbours of a closed polyline (takes out edge-snap jitter)."""
    pad = np.r_[p[-k:], p, p[:k]]
    return np.array([pad[i:i + 2 * k + 1].mean(0) for i in range(len(p))])


def _rounded_rect(pts: np.ndarray, rect) -> dict | None:
    """Fit a rounded rectangle: side-to-side sizes from the straight runs (so a burr or
    shadow at one corner doesn't count) and the corner radius from the arcs.
    None if the outline isn't one."""
    (cx, cy), (w, h), ang = rect
    t = math.radians(ang)
    R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    uv = (pts - [cx, cy]) @ R.T
    a, b = w / 2, h / 2
    sides = []
    for ax, half, other in ((0, a, b), (1, b, a)):
        mid = np.abs(uv[:, 1 - ax]) < other * 0.6  # middle 60 % of each side
        lo = uv[mid & (uv[:, ax] < -half * 0.8), ax]
        hi = uv[mid & (uv[:, ax] > half * 0.8), ax]
        if len(lo) < 5 or len(hi) < 5 or max(lo.std(), hi.std()) > 0.4:
            return None
        sides.append((np.median(lo), np.median(hi)))
    (u0, u1), (v0, v1) = sides
    radii = []
    for sx, ux in ((-1, u0), (1, u1)):
        for sy, vy in ((-1, v0), (1, v1)):
            q = uv[(uv[:, 0] * sx > 0) & (uv[:, 1] * sy > 0)]
            arc = q[(np.abs(q[:, 0]) < abs(ux) - 0.3) & (np.abs(q[:, 1]) < abs(vy) - 0.3)]
            if len(arc) < 4:
                radii.append(0.0)
                continue
            c, r, res = _fit_circle(arc)
            if np.sqrt((res ** 2).mean()) < 0.25 and r < min(a, b):
                radii.append(r)
    out = {"w": round(float(u1 - u0), 3), "h": round(float(v1 - v0), 3)}
    if len(radii) >= 3:
        out["corner_radius"] = round(float(np.median(radii)), 2)
    if out["w"] < out["h"]:
        out["w"], out["h"] = out["h"], out["w"]
    return out


def auto(bgr: np.ndarray, mat_scale: float = 1.0, lay: "mat.Layout" = mat.LAYOUT,
         calib: dict | None = None, dots_removed: bool = False) -> list[dict]:
    """Every part in the white field, measured: outline (top face), size, corner radius, holes.

    `calib` (calib.json) overrides mat_scale and lay, and is needed for a
    close-up. Returns measurement items (the same shapes the measuring page
    makes), named part / part_hole_1 ... (part_2, part_2_hole_1 ... when
    there's more than one).
    """
    nadir = None
    if calib:
        mat_scale, lay = float(calib.get("mat_scale", 1.0)), mat.layout_of(calib)
        nadir = calib.get("camera", {}).get("nadir_mm")
    H, W = bgr.shape[:2]
    if not dots_removed:
        bgr = remove_dots(bgr, dot_points(bgr.shape, calib, lay, mat_scale))
    if calib and calib.get("mode") == "dots":  # a close-up: no printing but dots, all of it is field
        fx0, fy0, fx1, fy1 = [int(round(v * PX_PER_MM)) for v in calib["field_mm"]]
        fx0, fy0, fx1, fy1 = fx0 + PX_PER_MM, fy0 + PX_PER_MM, fx1 - PX_PER_MM, fy1 - PX_PER_MM
        ignore = np.zeros((H, W), np.uint8)
    else:
        fx0, fy0, fx1, fy1 = [int(round(v * mat_scale * PX_PER_MM)) for v in lay.field]
        ignore = _ink((H, W), mat_scale, lay.version).copy()
    outside = np.ones((H, W), np.uint8)
    outside[fy0:fy1, fx0:fx1] = 0
    ignore |= outside
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    e = _edges(lab, ignore)

    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.5 * PX_PER_MM) | 1,) * 2)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, close)
    cs, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sil = np.zeros((H, W), np.uint8)
    cv2.drawContours(sil, cs, -1, 1, -1)
    sil = cv2.morphologyEx(sil, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PX_PER_MM + 1,) * 2))
    cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = sorted((c for c in cs if cv2.contourArea(c) > MIN_PART_MM2 * PX_PER_MM ** 2),
                key=cv2.contourArea, reverse=True)

    # the paper's colour, from a ring of mat around everything we found
    near = cv2.dilate(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8 * PX_PER_MM + 1,) * 2))
    ring = (near > 0) & (sil == 0) & (ignore == 0)
    paper = np.median(lab[ring], 0) if ring.sum() > 100 else np.median(lab[(sil == 0) & (ignore == 0)], 0)
    sil = _drop_shadows(bgr, sil, lab, paper)
    cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = sorted((c for c in cs if cv2.contourArea(c) > MIN_PART_MM2 * PX_PER_MM ** 2),
                key=cv2.contourArea, reverse=True)

    items = []
    for k, c in enumerate(cs):
        name = "part" if len(cs) == 1 else f"part_{k + 1}"
        c = c.reshape(-1, 2).astype(float)
        c = c[::max(1, PX_PER_MM // 2)]  # a point every 0.5 mm
        one = np.zeros((H, W), np.uint8)
        cv2.drawContours(one, [c.astype(np.int32).reshape(-1, 1, 2)], -1, 1, -1)
        n = _contour_normals(c, one)
        pts_mm = (c + 0.5) / PX_PER_MM
        wall = _wall_widths(gray, pts_mm, n, nadir)
        top = pts_mm + n * wall[:, None]
        for i in range(len(top)):  # the mask sits a little outside the edge: snap to it
            e, _ = _edge_along(gray, top[i], -n[i], -0.8, 0.8, prefer=0.0)
            if e is not None:
                top[i] = top[i] - n[i] * e
        top = _smooth_closed(top)

        top_px = (top * PX_PER_MM).astype(np.float32).reshape(-1, 1, 2)
        poly = cv2.approxPolyDP(top_px, 0.1 * PX_PER_MM, True).reshape(-1, 2) / PX_PER_MM
        face = np.zeros((H, W), np.uint8)
        cv2.fillPoly(face, [top_px.astype(np.int32)], 1)
        rect = cv2.minAreaRect(top_px)
        rw, rh = sorted(np.array(rect[1]) / PX_PER_MM, reverse=True)
        x, y, bw, bh = cv2.boundingRect(top_px)

        # holes: mat showing through, away from the edge
        inner = cv2.erode(face, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.6 * PX_PER_MM) | 1,) * 2))
        body0 = np.median(lab[inner > 0], 0)
        contrast = float(np.linalg.norm((body0 - paper) * DE_W))
        de = np.linalg.norm((lab - paper) * DE_W, axis=2)
        see = ((de < min(HOLE_DE, 0.4 * contrast)) & (inner > 0)).astype(np.uint8)
        see = cv2.morphologyEx(see, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        hcs, _ = cv2.findContours(see, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        body = np.median(lab[(inner > 0) & (see == 0)], 0)
        holes, circles = [], []
        for hc in sorted(hcs, key=cv2.contourArea, reverse=True):
            a = cv2.contourArea(hc) / PX_PER_MM ** 2
            if a < 1.0:
                continue
            hm = np.zeros((H, W), np.uint8)
            cv2.drawContours(hm, [hc], -1, 1, -1)
            band = (cv2.dilate(hm, np.ones((int(PX_PER_MM) * 2 + 1,) * 2, np.uint8)) > 0) & (hm == 0)
            if np.linalg.norm((np.median(lab[band], 0) - body) * DE_W) > 0.5 * contrast:
                continue  # paper-coloured artwork, not a hole: a hole sits in the part's own material
            (hx, hy), hr = cv2.minEnclosingCircle(hc)
            ctr = np.array([hx, hy]) / PX_PER_MM
            req = math.sqrt(a / math.pi)
            if a / (math.pi * (hr / PX_PER_MM) ** 2) > 0.8:  # round: fit it properly
                try:
                    circ = circle(gray, ctr, ctr + [req, 0])
                    if circ["rms"] < 0.15 and circ["coverage"] > 0.6:
                        circles.append(circ)
                        continue
                except ValueError:
                    pass
            hp = cv2.approxPolyDP(hc, 0.1 * PX_PER_MM, True).reshape(-1, 2)
            holes.append(((hp + 0.5) / PX_PER_MM).round(3).tolist())

        out = {"kind": "outline", "name": name, "auto": True,
               "points": poly.round(3).tolist(), "holes": holes,
               "bbox": [round(x / PX_PER_MM, 3), round(y / PX_PER_MM, 3), round(bw / PX_PER_MM, 3), round(bh / PX_PER_MM, 3)],
               "min_rect": {"w": round(float(rw), 3), "h": round(float(rh), 3), "angle": round(rect[2], 2)},
               "wall_mm": round(float(np.percentile(wall, 90)), 2)}
        rr = _rounded_rect(top, ((rect[0][0] / PX_PER_MM, rect[0][1] / PX_PER_MM),
                                 (rect[1][0] / PX_PER_MM, rect[1][1] / PX_PER_MM), rect[2]))
        if rr:
            out["min_rect"].update(w=rr["w"], h=rr["h"])
            if "corner_radius" in rr:
                out["corner_radius"] = rr["corner_radius"]
        items.append(out)
        for j, circ in enumerate(sorted(circles, key=lambda q: (q["center"][1], q["center"][0]))):
            items.append({**circ, "name": f"{name}_hole_{j + 1}", "auto": True})
    for i, m in enumerate(items):
        m.setdefault("id", f"auto{i}")
        m.setdefault("height", 0)
    return items
