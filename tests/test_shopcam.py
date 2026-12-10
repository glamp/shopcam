import asyncio
import io
import threading
import time

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Image as McpImage
from PIL import Image

from shopcam import mcp_server
from shopcam.server import create_app
from shopcam.store import SnapNotFound, Store


def jpeg(w=800, h=600, color="red", orientation=None) -> bytes:
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    if orientation:
        exif = Image.Exif()
        exif[0x0112] = orientation
        img.save(buf, "JPEG", exif=exif)
    else:
        img.save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = Store(tmp_path)
    monkeypatch.setattr(mcp_server, "_store", s)
    return s


@pytest.fixture
def client(store):
    return TestClient(create_app(store))


def test_upload_note_and_list(client, store):
    r = client.post("/api/snaps", files={"file": ("p.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 200
    meta = r.json()
    assert meta["pending"] is True and meta["note"] == ""

    r = client.patch(f"/api/snaps/{meta['id']}",
                     json={"note": " the hinge didn't rotate ", "pending": False})
    assert r.json()["note"] == "the hinge didn't rotate"
    assert r.json()["pending"] is False
    assert client.get("/api/snaps").json()[0]["id"] == meta["id"]
    assert client.get(f"/snaps/{meta['id']}/thumb.jpg").status_code == 200


def test_rejects_non_images(client):
    r = client.post("/api/snaps", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_exif_rotation_is_applied(store):
    # Orientation 6 = phone held upright: stored landscape, displayed portrait.
    meta = store.add(jpeg(800, 600, orientation=6), "p.jpg")
    assert (meta["width"], meta["height"]) == (600, 800)
    assert Image.open(store.image_path(meta["id"])).size == (600, 800)


def test_path_traversal_is_refused(store, client):
    with pytest.raises(SnapNotFound):
        store.get("../../etc")
    assert client.get("/snaps/..%2F..%2Fetc/image.jpg").status_code == 404


def test_mcp_get_latest_returns_note_and_downscaled_image(store):
    m = store.add(jpeg(4000, 3000), "p.jpg", note="see the gap", pending=False)
    out = mcp_server.get_snap("latest")
    assert m["id"] in out[0] and "see the gap" in out[0]
    img = Image.open(io.BytesIO(out[1].data))
    assert max(img.size) == 1568


def test_mcp_batch_comes_back_together(store):
    a = store.add(jpeg(color="red"), "a.jpg", note="two angles", batch="b1", pending=False)
    time.sleep(1.1)  # ids are per-second
    store.add(jpeg(color="blue"), "b.jpg", note="two angles", batch="b1", pending=False)
    out = mcp_server.get_snap("latest")
    assert sum(isinstance(x, McpImage) for x in out) == 2
    assert a["id"] in out[0]  # oldest first


def test_mcp_crop_is_full_resolution(store):
    store.add(jpeg(4000, 3000), "p.jpg", pending=False)
    out = mcp_server.get_image_crop("latest", 0.5, 0.5, 0.25, 0.25)
    assert Image.open(io.BytesIO(out[1].data)).size == (1000, 750)
    assert "(2000,1500)-(3000,2250)" in out[0]


def test_mcp_wait_for_snap_waits_for_the_note(store):
    store.add(jpeg(), "old.jpg", pending=False)
    time.sleep(1.1)

    def phone():
        time.sleep(0.3)
        m = store.add(jpeg(), "new.jpg")  # uploads first, pending
        time.sleep(1.0)
        store.update(m["id"], note="this part rotated wrong", pending=False)

    threading.Thread(target=phone).start()
    out = asyncio.run(mcp_server.wait_for_snap(timeout_s=10))
    assert "this part rotated wrong" in out[0]


def test_mcp_wait_times_out(store):
    out = asyncio.run(mcp_server.wait_for_snap(timeout_s=1))
    assert out == ["No new snap within 1s."]


def test_request_photo_round_trip(store, client):
    def phone():
        for _ in range(50):  # the page polls /api/request
            req = client.get("/api/request").json()
            if req:
                break
            time.sleep(0.1)
        assert req["text"] == "the hinge from the side"
        m = client.post("/api/snaps", files={"file": ("p.jpg", jpeg(), "image/jpeg")},
                        data={"request_id": req["id"]}).json()
        client.patch(f"/api/snaps/{m['id']}", json={"note": "here", "pending": False})

    threading.Thread(target=phone).start()
    out = asyncio.run(mcp_server.request_photo("the hinge from the side", timeout_s=10))
    text = "\n".join(x for x in out if isinstance(x, str))
    assert "notifications aren't set up" in text  # no ntfy topic in a fresh store
    assert "you asked for: the hinge from the side" in text and "note: here" in text
    assert client.get("/api/request").json() == {}  # cleared once answered


def test_get_recent_and_show(store, monkeypatch):
    for i in range(5):
        store.add(jpeg(3000, 2000), f"{i}.jpg", note=f"n{i}", pending=False)
        time.sleep(1.05)
    out = mcp_server.get_recent(3)
    notes = [x for x in out if isinstance(x, str)][1:]
    assert [n.split("note: ")[1] for n in notes] == ["n2", "n3", "n4"]
    big = mcp_server.get_recent(5)
    assert max(Image.open(io.BytesIO(big[2].data)).size) == 1024  # smaller when n > 4

    calls = []
    monkeypatch.setattr(mcp_server.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    msg = mcp_server.show_snaps(2)
    assert calls[0][:3] == ["open", "-a", "Preview"] and len(calls[0]) == 5
    assert msg.startswith("Opened 2 photo(s)")
