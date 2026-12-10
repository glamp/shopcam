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


def outline(gray, inside, tolerance_mm: float = 0.1) -> dict:
    """Contour of the part containing `inside`: the region that differs from the white mat."""
    fx0, fy0, fx1, fy1 = [v * PX_PER_MM for v in FIELD]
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
        return {"width_mm": round(float(x1 - x0), 3), "height_mm": round(float(y1 - y0), 3),
                "min_rect_mm": [round(m["min_rect"]["w"] * s, 3), round(m["min_rect"]["h"] * s, 3)],
                "points": len(pts), "holes": len(m.get("holes", []))}
    if k == "angle":
        a, o, b = (np.asarray(m[p], float) for p in ("p1", "vertex", "p2"))
        v1, v2 = a - o, b - o
        ang = math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2))
        return {"deg": round(abs(ang), 2)}
    return {}
