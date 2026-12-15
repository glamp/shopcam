"""Snap storage: one folder per snap under SHOPCAM_HOME (default ~/shopcam).

    ~/shopcam/snaps/<id>/
        upload.<ext>   bytes exactly as the phone sent them
        image.jpg      upright (EXIF orientation applied), RGB, what Claude sees
        meta.json      written last; a folder without it is ignored
        calib.json     if the photo shows the measuring mat (see mat.py)
        flat.jpg       ... the true-scale top view, 20 px per mm
        measurements.json  marked-up dimensions, and what Claude asked for

A snap is "pending" from upload until the phone sends its note (or skips it).
The photo uploads the moment it's taken, while the user is still dictating, so
Claude can wait for the note without making the upload wait for it.
"""

from __future__ import annotations

import io
import json
import os
import secrets
import time
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


def default_root() -> Path:
    return Path(os.environ.get("SHOPCAM_HOME", "~/shopcam")).expanduser()


class SnapNotFound(KeyError):
    pass


class Store:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else default_root()
        self.snaps_dir = self.root / "snaps"
        self.snaps_dir.mkdir(parents=True, exist_ok=True)

    # ---- writing -------------------------------------------------------

    def add(self, data: bytes, filename: str = "photo.jpg", note: str = "",
            pending: bool = True, batch: str | None = None,
            request_id: str | None = None, created_ts: float | None = None,
            relay_id: str | None = None, request_text: str | None = None) -> dict:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            ext = ".jpg"
        img = Image.open(io.BytesIO(data))  # raises on non-images
        img = ImageOps.exif_transpose(img).convert("RGB")

        now = datetime.fromtimestamp(created_ts) if created_ts else datetime.now()
        snap_id = now.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        d = self.snaps_dir / snap_id
        d.mkdir()
        (d / f"upload{ext}").write_bytes(data)
        img.save(d / "image.jpg", quality=92)

        meta = {
            "id": snap_id,
            "created": now.isoformat(timespec="seconds"),
            "created_ts": created_ts or time.time(),
            "note": note.strip(),
            "pending": pending,
            "batch": batch,
            "request": request_text or self._request_text(request_id),
            "relay_id": relay_id,
            "width": img.width,
            "height": img.height,
        }
        meta["mat"] = self._calibrate(d, img, data)
        self._write_meta(d, meta)
        return meta

    def _calibrate(self, d: Path, img: Image.Image, data: bytes | None = None) -> dict | None:
        """If the photo shows the mat: write calib.json + flat.jpg; return a summary."""
        try:
            import cv2
            import numpy as np

            from . import mat
        except ImportError:
            return None
        try:
            bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            focal = mat.focal_35mm(io.BytesIO(data) if data else next(d.glob("upload.*"), None))
            cal = mat.calibrate(bgr, focal, float(self.config().get("mat_scale", 1.0)))
        except Exception:
            return None
        for f in ("calib.json", "flat.jpg"):
            (d / f).unlink(missing_ok=True)
        if cal is None:
            return None
        cv2.imwrite(str(d / "flat.jpg"), mat.flatten(bgr, cal), [cv2.IMWRITE_JPEG_QUALITY, 93])
        cj = cal.to_json()
        (d / "calib.json").write_text(json.dumps(cj, indent=2))
        out = {"markers": cj["markers"], "rms_mm": cj["rms_mm"], "tilt_deg": cj["camera"]["tilt_deg"],
               "camera_height_mm": cj["camera"]["height_mm"]}
        if cj.get("mode") == "dots":
            out.update(mode="dots", dots=cj["dots"])
        return out

    def recalibrate(self, snap_id: str) -> dict:
        """Run the mat detection again (e.g. after `shopcam mat-scale`)."""
        meta = self.get(snap_id)
        d = self.snaps_dir / meta["id"]
        with Image.open(d / "image.jpg") as im:
            meta["mat"] = self._calibrate(d, im.convert("RGB"))
        self._write_meta(d, meta)
        return meta

    # ---- measurements -----------------------------------------------------

    def calib(self, snap_id: str) -> dict | None:
        f = self.snaps_dir / self.get(snap_id)["id"] / "calib.json"
        return json.loads(f.read_text()) if f.is_file() else None

    def flat_path(self, snap_id: str) -> Path:
        return self.snaps_dir / self.get(snap_id)["id"] / "flat.jpg"

    def measurements(self, snap_id: str) -> dict:
        f = self.snaps_dir / self.get(snap_id)["id"] / "measurements.json"
        try:
            return json.loads(f.read_text())
        except FileNotFoundError:
            return {"todo": [], "items": [], "done": False, "auto": False, "note": ""}

    def save_measurements(self, snap_id: str, data: dict) -> dict:
        d = self.snaps_dir / self.get(snap_id)["id"]
        data = {"todo": data.get("todo", []), "items": data.get("items", []),
                "done": bool(data.get("done")), "auto": bool(data.get("auto")),
                "note": str(data.get("note") or ""), "updated": time.time()}
        tmp = d / "measurements.json.tmp"
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(d / "measurements.json")
        return data

    def update(self, snap_id: str, note: str | None = None,
               pending: bool | None = None) -> dict:
        meta = self.get(snap_id)
        if note is not None:
            meta["note"] = note.strip()
        if pending is not None:
            meta["pending"] = pending
        self._write_meta(self.snaps_dir / meta["id"], meta)
        return meta

    def _write_meta(self, d: Path, meta: dict) -> None:
        tmp = d / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(d / "meta.json")

    # ---- photo requests (Claude asks, the phone shows it) ---------------

    @property
    def _request_file(self) -> Path:
        return self.root / "request.json"

    def set_request(self, text: str) -> dict:
        req = {"id": secrets.token_hex(4), "text": text.strip(),
               "created": datetime.now().isoformat(timespec="seconds")}
        tmp = self.root / "request.json.tmp"
        tmp.write_text(json.dumps(req))
        tmp.replace(self._request_file)
        return req

    def get_request(self) -> dict | None:
        try:
            return json.loads(self._request_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def clear_request(self, request_id: str | None = None) -> None:
        req = self.get_request()
        if req and (request_id is None or req["id"] == request_id):
            self._request_file.unlink(missing_ok=True)

    def _request_text(self, request_id: str | None) -> str | None:
        req = self.get_request()
        return req["text"] if req and request_id and req["id"] == request_id else None

    # ---- config ----------------------------------------------------------

    def config(self) -> dict:
        try:
            return json.loads((self.root / "config.json").read_text())
        except FileNotFoundError:
            return {}

    def save_config(self, cfg: dict) -> None:
        (self.root / "config.json").write_text(json.dumps(cfg, indent=2))

    # ---- reading -------------------------------------------------------

    def list(self, limit: int = 20) -> list[dict]:
        """Newest first."""
        out = []
        for d in sorted(self.snaps_dir.iterdir(), reverse=True):
            m = d / "meta.json"
            if m.is_file():
                out.append(json.loads(m.read_text()))
                if len(out) >= limit:
                    break
        return out

    def get(self, snap_id: str = "latest") -> dict:
        if snap_id == "latest":
            snaps = self.list(1)
            if not snaps:
                raise SnapNotFound("no snaps yet")
            return snaps[0]
        m = self.snaps_dir / snap_id / "meta.json"
        if "/" in snap_id or ".." in snap_id or not m.is_file():
            raise SnapNotFound(snap_id)
        return json.loads(m.read_text())

    def image_path(self, snap_id: str) -> Path:
        return self.snaps_dir / self.get(snap_id)["id"] / "image.jpg"
