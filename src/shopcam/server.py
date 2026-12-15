"""Local web server: the phone capture page and the upload API."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .images import jpeg_bytes
from .store import SnapNotFound, Store

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 40 * 1024 * 1024


class Fit(BaseModel):
    kind: str
    points: list[list[float]]
    snap: bool = True


class Measurements(BaseModel):
    todo: list[dict] = []
    items: list[dict] = []
    done: bool = False
    note: str = ""


def with_values(items: list[dict], calib: dict) -> list[dict]:
    from .measure import value
    out = []
    for m in items:
        m = dict(m)
        try:
            m["value"] = value(m, calib["camera"])
        except Exception as e:  # a half-made item shouldn't sink the save
            m["value"] = {"error": str(e)}
        out.append(m)
    return out


def auto_fill(store: Store, snap_id: str) -> dict:
    """Measure the parts on a mat photo automatically, once; the user confirms on the page."""
    ms = store.measurements(snap_id)
    if ms.get("auto"):
        return ms
    from .measure import auto, load_flat
    c = store.calib(snap_id) or {}
    bgr = load_flat(store.flat_path(snap_id), c)
    try:
        found = auto(bgr, calib=c, dots_removed=True) if bgr is not None else []
    except Exception:
        found = []
    names = {m["name"] for m in ms["items"]}
    items = ms["items"] + [m for m in found if m["name"] not in names]
    return store.save_measurements(snap_id, {**ms, "items": items, "auto": True})


class NotePatch(BaseModel):
    note: str | None = None
    pending: bool | None = None


def create_app(store: Store | None = None) -> FastAPI:
    store = store or Store()
    app = FastAPI(title="shopcam")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/manifest.webmanifest")
    def manifest():
        return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")

    @app.get("/sw.js")
    def service_worker():
        return FileResponse(STATIC / "sw.js", media_type="text/javascript")

    @app.post("/api/snaps")
    async def upload(file: UploadFile = File(...), note: str = Form(""),
                     batch: str | None = Form(None), pending: bool = Form(True),
                     request_id: str | None = Form(None)):
        data = await file.read()
        if not data:
            raise HTTPException(400, "empty upload")
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "file too large")
        try:
            return store.add(data, file.filename or "photo.jpg", note=note,
                             pending=pending, batch=batch,
                             request_id=request_id)
        except Exception as e:  # PIL can't read it
            raise HTTPException(400, f"not an image: {e}")

    @app.patch("/api/snaps/{snap_id}")
    def patch(snap_id: str, body: NotePatch):
        try:
            return store.update(snap_id, note=body.note, pending=body.pending)
        except SnapNotFound:
            raise HTTPException(404, "no such snap")

    @app.get("/api/config")
    def config():
        return {"transcribe": False}  # the mic button needs the relay (Workers AI)

    @app.get("/api/request")
    def current_request():
        return store.get_request() or {}

    @app.get("/api/snaps")
    def list_snaps(limit: int = 30):
        return store.list(limit)

    @app.get("/snaps/{snap_id}/thumb.jpg")
    def thumb(snap_id: str):
        try:
            data, _ = jpeg_bytes(store.image_path(snap_id), max_px=480, quality=75)
        except SnapNotFound:
            raise HTTPException(404, "no such snap")
        return Response(data, media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=86400"})

    @app.get("/snaps/{snap_id}/image.jpg")
    def image(snap_id: str):
        try:
            return FileResponse(store.image_path(snap_id))
        except SnapNotFound:
            raise HTTPException(404, "no such snap")

    # ---- measure mode -------------------------------------------------------

    flat_cache: dict[str, object] = {}

    def gray(snap_id: str):
        """The flattened photo in grey, the dot grid painted out, for the measuring tools."""
        import cv2

        from .measure import load_flat
        if snap_id not in flat_cache:
            flat_cache.clear()
            flat_cache[snap_id] = load_flat(store.flat_path(snap_id), store.calib(snap_id), cv2.IMREAD_GRAYSCALE)
        return flat_cache[snap_id]

    def calib_or_404(snap_id: str) -> dict:
        try:
            c = store.calib(snap_id)
        except SnapNotFound:
            raise HTTPException(404, "no such snap")
        if not c:
            raise HTTPException(409, "this photo doesn't show the measuring mat")
        return c

    @app.get("/measure/{snap_id}")
    def measure_page(snap_id: str):
        return FileResponse(STATIC / "measure.html")

    @app.get("/api/snaps/{snap_id}/measure")
    def measure_state(snap_id: str):
        try:
            meta = store.get(snap_id)
        except SnapNotFound:
            raise HTTPException(404, "no such snap")
        c = calib_or_404(meta["id"])
        ms = auto_fill(store, meta["id"])
        ms["items"] = with_values(ms["items"], c)
        return {"snap": meta, "calib": {k: v for k, v in c.items() if k != "H"}, "measurements": ms}

    @app.post("/api/snaps/{snap_id}/fit")
    def fit(snap_id: str, body: Fit):
        from . import measure
        c = calib_or_404(snap_id)
        g, p = gray(snap_id), body.points
        try:
            if body.kind == "distance" and len(p) == 2:
                return measure.distance(g, p[0], p[1], snap=body.snap)
            if body.kind == "circle" and len(p) == 2:
                return measure.circle(g, p[0], p[1])
            if body.kind == "outline" and len(p) == 1:
                return measure.outline(g, p[0], field=c.get("field_mm") or measure.FIELD)
            if body.kind == "angle" and len(p) == 3:
                return {"kind": "angle", "p1": p[0], "vertex": p[1], "p2": p[2]}
        except ValueError as e:
            raise HTTPException(422, str(e))
        raise HTTPException(400, "bad measurement")

    @app.put("/api/snaps/{snap_id}/measurements")
    def save_measurements(snap_id: str, body: Measurements):
        c = calib_or_404(snap_id)
        items = [{k: v for k, v in m.items() if k != "value"} for m in body.items]
        saved = store.save_measurements(snap_id, {"todo": body.todo, "items": items, "done": body.done,
                                                  "auto": True, "note": body.note})
        saved["items"] = with_values(saved["items"], c)
        return saved

    @app.post("/api/snaps/{snap_id}/auto")
    def redetect(snap_id: str):
        """Run the automatic measuring again; returns what it finds (doesn't save)."""
        from .measure import auto, load_flat
        c = calib_or_404(snap_id)
        found = auto(load_flat(store.flat_path(snap_id), c), calib=c, dots_removed=True)
        return {"items": with_values(found, c)}

    @app.get("/snaps/{snap_id}/flat.jpg")
    def flat(snap_id: str):
        try:
            f = store.flat_path(snap_id)
        except SnapNotFound:
            raise HTTPException(404, "no such snap")
        if not f.is_file():
            raise HTTPException(404, "not a mat photo")
        return FileResponse(f)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
