import io
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Image as McpImage
from PIL import Image

from shopcam import mcp_server, video
from shopcam.server import create_app
from shopcam.store import Store

from test_shopcam import jpeg


def make_video(path: Path, scenes=("red", "green", "testsrc"), seconds=2, audio=True,
               size="640x480") -> Path:
    """Solid-colour / test-pattern scenes, `seconds` each, with an optional tone."""
    args = [video.ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error"]
    for s in scenes:
        src = f"testsrc=s={size}:d={seconds}:r=30" if s == "testsrc" else f"color={s}:s={size}:d={seconds}:r=30"
        args += ["-f", "lavfi", "-i", src]
    n = len(scenes)
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={n * seconds}"]
    chain = "".join(f"[{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    args += ["-filter_complex", chain, "-map", "[v]"]
    if audio:
        args += ["-map", f"{n}:a", "-c:a", "aac", "-shortest"]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(args, check=True)
    return path


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = Store(tmp_path / "home")
    monkeypatch.setattr(mcp_server, "_store", s)
    return s


def fake_transcriber(audio: bytes) -> dict:
    assert len(audio) > 1000
    return {"text": "the latch slips here", "segments": [
        {"start": 0.4, "end": 2.0, "text": "the latch"}, {"start": 3.1, "end": 4.0, "text": " slips here"}]}


def test_probe(tmp_path):
    info = video.probe(make_video(tmp_path / "v.mp4"))
    assert info == {"duration_s": 6.0, "width": 640, "height": 480, "has_audio": True}
    with pytest.raises(ValueError):
        (tmp_path / "x.mp4").write_bytes(jpeg())
        video.probe(tmp_path / "x.mp4")


def test_keyframes_catch_scene_changes(tmp_path):
    v = make_video(tmp_path / "v.mp4")
    frames = video.keyframes(v, tmp_path / "f", max_frames=6, duration_s=6)
    ts = [f["t"] for f in frames]
    assert len(frames) <= 6 and ts == sorted(ts)
    assert 0.0 in ts and 2.0 in ts and 4.0 in ts  # first frame + each cut
    for f in frames:
        assert (tmp_path / "f" / f["file"]).is_file()


def test_keyframes_static_clip_spreads_out(tmp_path):
    v = make_video(tmp_path / "v.mp4", scenes=("gray",), seconds=8, audio=False)
    ts = [f["t"] for f in video.keyframes(v, tmp_path / "f", max_frames=4)]
    assert len(ts) == 4 and ts[0] == 0.0 and ts[-1] >= 7.0


def test_store_add_video(store, tmp_path):
    v = make_video(tmp_path / "v.mp4")
    m = store.add_video(v, "IMG_1.MOV", note="watch the latch", pending=False,
                        batch="b1", transcriber=fake_transcriber)
    assert not v.exists()  # moved in
    assert m["kind"] == "video" and m["duration_s"] == 6.0 and (m["width"], m["height"]) == (640, 480)
    d = store.snaps_dir / m["id"]
    assert (d / "upload.mov").is_file() and (d / "image.jpg").is_file()
    assert all((d / "frames" / f["file"]).is_file() for f in m["frames"])
    assert store.transcript(m["id"])["text"] == "the latch slips here"


def test_store_add_video_without_sound_or_transcriber(store, tmp_path, monkeypatch):
    m = store.add_video(make_video(tmp_path / "a.mp4", audio=False), "a.mp4")
    assert store.transcript(m["id"]).get("none") == "no sound"
    monkeypatch.setattr(video, "whisper_cli", lambda audio: None)
    m = store.add_video(make_video(tmp_path / "b.mp4"), "b.mp4")
    assert "no transcriber" in store.transcript(m["id"])["error"]

    def broken(audio):
        raise RuntimeError("relay down")
    m = store.add_video(make_video(tmp_path / "c.mp4"), "c.mp4", transcriber=broken)
    assert store.transcript(m["id"])["error"] == "relay down"


def test_bad_video_leaves_nothing(store, tmp_path):
    bad = tmp_path / "x.mov"
    bad.write_bytes(b"\0" * 5000)
    with pytest.raises(ValueError):
        store.add_video(bad, "x.mov")
    assert store.list() == []


def test_local_server_video_upload(store, tmp_path, monkeypatch):
    monkeypatch.setattr(video, "whisper_cli", lambda audio: None)
    client = TestClient(create_app(store))
    data = make_video(tmp_path / "v.mp4").read_bytes()
    r = client.post("/api/snaps", files={"file": ("IMG_2.MOV", data, "video/quicktime")},
                    data={"batch": "b9"})
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["kind"] == "video" and m["pending"] is True and m["batch"] == "b9"
    assert client.get(f"/snaps/{m['id']}/thumb.jpg").status_code == 200
    assert client.get("/api/config").json()["chunked"] is False
    r = client.post("/api/snaps", files={"file": ("x.mov", b"junk" * 500, "video/quicktime")})
    assert r.status_code == 400
    assert not list(store.root.glob("*.part"))


def test_mcp_video_and_batch(store, tmp_path):
    a = store.add(jpeg(color="red"), "a.jpg", note="latch", batch="b1", pending=False)
    time.sleep(1.1)
    store.add(jpeg(color="blue"), "b.jpg", note="latch", batch="b1", pending=False)
    time.sleep(1.1)
    v = store.add_video(make_video(tmp_path / "v.mp4"), "v.mov", note="latch", batch="b1",
                        pending=False, transcriber=fake_transcriber)
    out = mcp_server.get_snap("latest")
    texts = [x for x in out if isinstance(x, str)]
    n_img = sum(isinstance(x, McpImage) for x in out)
    assert n_img == 2 + len(v["frames"])
    desc = next(t for t in texts if "video 6.0 s" in t)
    assert "[00:00] the latch" in desc and "[00:03] slips here" in desc
    assert any(t.endswith("t=2.0s") for t in texts)

    fr = mcp_server.get_video_frame(v["id"], 3.0)
    assert isinstance(fr[1], McpImage) and Image.open(io.BytesIO(fr[1].data)).size == (640, 480)
    assert "photo, not a video" in mcp_server.get_video_frame(a["id"], 0)[0]


def test_get_recent_caps_video_frames(store, tmp_path):
    for i in range(4):
        store.add(jpeg(), f"{i}.jpg", pending=False)
        time.sleep(1.05)
    store.add_video(make_video(tmp_path / "v.mp4", scenes=("red", "green", "blue", "testsrc")),
                    "v.mov", pending=False, transcriber=fake_transcriber)
    out = mcp_server.get_recent(5)
    assert sum(isinstance(x, McpImage) for x in out) == 4 + 6


def test_portrait_iphone_clip_is_upright(tmp_path):
    # iPhones store portrait video landscape with a "rotate 90" display matrix.
    src = make_video(tmp_path / "v.mp4", audio=False)
    rot = tmp_path / "rot.mov"
    subprocess.run([video.ffmpeg_exe(), "-y", "-loglevel", "error", "-display_rotation", "90",
                    "-i", str(src), "-c", "copy", str(rot)], check=True)
    info = video.probe(rot)
    assert (info["width"], info["height"]) == (480, 640)
    f = video.keyframes(rot, tmp_path / "f", max_frames=2)[0]
    assert Image.open(tmp_path / "f" / f["file"]).size == (480, 640)
    assert Image.open(io.BytesIO(video.frame_at(rot, 1.0))).size == (480, 640)
