"""Image helpers shared by the web server and the MCP server."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

# Claude's vision downsamples anything with a long side over ~1568 px, so
# sending more just costs bandwidth. Detail comes from crops instead.
CLAUDE_MAX_PX = 1568


def jpeg_bytes(path: Path, max_px: int = CLAUDE_MAX_PX,
               box: tuple[float, float, float, float] | None = None,
               quality: int = 88) -> tuple[bytes, tuple[int, int, int, int]]:
    """Load an image, optionally crop, scale down to max_px, return JPEG bytes.

    box is (x, y, w, h) as fractions of the full image (0..1). Returns the
    bytes plus the crop in full-resolution pixels (left, top, right, bottom).
    """
    img = Image.open(path)
    W, H = img.size
    if box:
        x, y, w, h = (min(max(v, 0.0), 1.0) for v in box)
        left, top = round(x * W), round(y * H)
        right, bottom = min(W, round((x + w) * W)), min(H, round((y + h) * H))
        if right - left < 1 or bottom - top < 1:
            raise ValueError("crop box is empty")
        img = img.crop((left, top, right, bottom))
        px_box = (left, top, right, bottom)
    else:
        px_box = (0, 0, W, H)
    img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue(), px_box
