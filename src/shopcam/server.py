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


class NotePatch(BaseModel):
    note: str | None = None
    pending: bool | None = None


def create_app(store: Store | None = None) -> FastAPI:
    store = store or Store()
    app = FastAPI(title="shopcam")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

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

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
