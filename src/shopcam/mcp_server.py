"""MCP server (stdio): lets Claude see what the user snapped on their phone."""

from __future__ import annotations

import asyncio
import subprocess
import time

from mcp.server.mcpserver import Image, MCPServer

from .images import CLAUDE_MAX_PX, jpeg_bytes
from .notify import push
from .relay import Relay, RelayError
from .store import SnapNotFound, Store
from .video import transcript_lines

INSTRUCTIONS = """\
shopcam: photos the user takes on their iPhone, usually of physical parts
(3D prints, hardware, fixtures), each with an optional dictated note.
"see the latest photo" / "I just sent a pic" → get_snap("latest").
Need the user to show you something → request_photo("what to shoot"): it
pushes a notification to their phone and returns the photo once taken.
Need detail (a gap, a thread, a label) → get_image_crop on that region.
Notes come from iOS dictation, so expect speech-to-text slips.
Need real dimensions (mm) → request_measurements(): the part goes on the
printed shopcam mat and is measured automatically (outline, size, corner
radius, holes; 0.05 mm/px); the user checks it on their Mac and sends it.
No item list needed; add items only for extra features you need by name.
id="new" asks for the photo too. Outlines for build123d/OpenSCAD → get_outline.
The user can also send videos (e.g. showing how a part moves or fails): they
come back as timestamped keyframes plus a transcript of what was said; use
get_video_frame(id, t_s) for a frame between keyframes. request_photo can ask
for a video ("short video of the hinge opening and closing").
"""

mcp = MCPServer("shopcam", instructions=INSTRUCTIONS)
_store: Store | None = None


def store() -> Store:
    global _store
    if _store is None:
        _store = Store()
    return _store


_relay_problem: str | None = None


def sync() -> None:
    """Pull anything new from the Cloudflare relay, if one is configured."""
    global _relay_problem
    relay = Relay.from_config(store())
    if relay is None:
        return
    try:
        relay.sync()
        _relay_problem = None
    except RelayError as e:
        _relay_problem = f"(Relay unreachable, showing local photos only: {e})"


def _note_relay(out: list) -> list:
    if _relay_problem:
        out.insert(0, _relay_problem)
    return out


def _describe(meta: dict) -> str:
    note = meta["note"] or "(no note)"
    status = " [note still being dictated]" if meta.get("pending") else ""
    asked = f"\nyou asked for: {meta['request']}" if meta.get("request") else ""
    batch = f"\nbatch: {meta['batch']}" if meta.get("batch") else ""
    mat = ""
    if meta.get("mat"):
        mm = meta["mat"]
        how = " (a close-up, read from the dot grid)" if mm.get("mode") == "dots" else ""
        mat = (f"\non the measuring mat: yes{how} (±{mm['rms_mm']:.2f} mm fit, tilt {mm['tilt_deg']}°), "
               "measurable with request_measurements")
        try:
            got = store().measurements(meta["id"])["items"]
            if got:
                mat += f"; {len(got)} measurement(s): " + ", ".join(m["name"] for m in got)
        except SnapNotFound:
            pass
    if meta.get("kind") == "video":
        return (f"snap {meta['id']} taken {meta['created']}: video {meta.get('duration_s', 0):.1f} s, "
                f"{meta['width']}x{meta['height']} px, {len(meta.get('frames', []))} keyframes"
                f"{status}{batch}{asked}\nnote: {note}\n{_transcript_text(meta)}")
    return (f"snap {meta['id']} taken {meta['created']}, "
            f"{meta['width']}x{meta['height']} px{status}{batch}{asked}{mat}\nnote: {note}")


def _transcript_text(meta: dict) -> str:
    try:
        tr = store().transcript(meta["id"]) or {}
    except SnapNotFound:
        tr = {}
    if tr.get("none"):
        return "transcript: (no sound)"
    if tr.get("error"):
        return f"transcript: (not transcribed: {tr['error']})"
    lines = transcript_lines(tr)
    return "transcript (speech-to-text, expect slips):\n" + lines if lines.strip() else "transcript: (no speech)"


def _spread(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)] if k > 1 else items[:1]


VIDEO_FRAME_PX = 1024


def _snap_content(meta: dict, max_px: int = CLAUDE_MAX_PX, max_frames: int | None = None) -> list:
    if meta.get("kind") == "video":
        frames = meta.get("frames") or []
        if max_frames:
            frames = _spread(frames, max_frames)
        out: list = [_describe(meta)]
        for f in frames:
            data, _ = jpeg_bytes(store().frame_path(meta["id"], f["file"]),
                                 max_px=min(max_px, VIDEO_FRAME_PX))
            out += [f"snap {meta['id']} t={f['t']:.1f}s", Image(data=data, format="jpeg")]
        return out
    data, _ = jpeg_bytes(store().image_path(meta["id"]), max_px=max_px)
    return [_describe(meta), Image(data=data, format="jpeg")]


def _batch_mates(meta: dict) -> list[dict]:
    if not meta.get("batch"):
        return [meta]
    mates = [m for m in store().list(50) if m.get("batch") == meta["batch"]]
    return sorted(mates, key=lambda m: m["id"]) or [meta]


@mcp.tool()
def list_snaps(limit: int = 10) -> str:
    """List recent snaps, newest first: id, time, note."""
    sync()
    snaps = store().list(limit)
    if not snaps:
        return "No snaps yet. Ask the user to take one in the shopcam page on their phone."
    return "\n\n".join(_describe(m) for m in snaps)


@mcp.tool()
def get_snap(id: str = "latest", include_batch: bool = True) -> list:
    """Get a snap's photo and note. id is a snap id or "latest".

    Photos and videos sent together share a batch and one note; with
    include_batch, all of them come back together. A video comes back as its
    transcript plus timestamped keyframes.
    """
    sync()
    try:
        meta = store().get(id)
    except SnapNotFound:
        return [f"No snap {id!r}. Use list_snaps to see what exists."]
    metas = _batch_mates(meta) if include_batch else [meta]
    out: list = []
    for m in metas:
        out += _snap_content(m)
    return _note_relay(out)


MAX_RECENT = 12


@mcp.tool()
def get_recent(n: int = 3) -> list:
    """Get the last n photos (max 12), oldest first, each with its note.

    Images are sent smaller when n > 4 to keep context down; use
    get_image_crop on any of them for detail.
    """
    sync()
    metas = list(reversed(store().list(max(1, min(n, MAX_RECENT)))))
    if not metas:
        return _note_relay(["No snaps yet."])
    max_px = CLAUDE_MAX_PX if len(metas) <= 4 else 1024
    out: list = [f"{len(metas)} most recent photo(s), oldest first:"]
    for m in metas:
        out += _snap_content(m, max_px=max_px, max_frames=6 if len(metas) > 4 else None)
    return _note_relay(out)


@mcp.tool()
def get_video_frame(id: str, t_s: float, max_px: int = CLAUDE_MAX_PX) -> list:
    """One frame of a video snap at t_s seconds, at full resolution: for
    detail between the keyframes get_snap returned."""
    try:
        meta = store().get(id)
    except SnapNotFound:
        return [f"No snap {id!r}."]
    if meta.get("kind") != "video":
        return [f"Snap {meta['id']} is a photo, not a video; use get_image_crop."]
    from .video import frame_at
    path = store().video_path(meta["id"])
    t = min(max(0.0, t_s), max(0.0, meta.get("duration_s", 0) - 0.05))
    try:
        data = frame_at(path, t, max_px=max_px)
    except Exception as e:
        return [f"Couldn't get a frame at {t_s}s: {e}"]
    return [f"snap {meta['id']} frame at t={t:.2f}s of {meta.get('duration_s', 0):.1f}s",
            Image(data=data, format="jpeg")]


def _resolve(ids: list[str] | None, n: int) -> list[dict]:
    if ids:
        return [store().get(i) for i in ids]
    return list(reversed(store().list(max(1, min(n, MAX_RECENT)))))


@mcp.tool()
def show_snaps(n: int = 1, ids: list[str] | None = None) -> str:
    """Open photos on the user's Mac in Preview so they can check they're the
    right ones. Shows the last n photos, or the given ids.
    """
    sync()
    try:
        metas = _resolve(ids, n)
    except SnapNotFound as e:
        return f"No snap {e}."
    if not metas:
        return "No snaps yet."
    paths = [str(store().image_path(m["id"])) for m in metas]
    try:
        subprocess.run(["open", "-a", "Preview", *paths], check=True,
                       capture_output=True, timeout=15)
    except Exception as e:
        return f"Couldn't open Preview: {e}. Files: {', '.join(paths)}"
    return f"Opened {len(paths)} photo(s) in Preview: " + ", ".join(m["id"] for m in metas)


@mcp.tool()
def get_image_crop(id: str, x: float, y: float, w: float, h: float,
                   max_px: int = CLAUDE_MAX_PX) -> list:
    """Zoom in on part of a snap at full resolution.

    x, y, w, h are fractions (0..1) of the full image: x=0.5, y=0, w=0.5, h=0.5
    is the top-right quarter.
    """
    try:
        meta = store().get(id)
        data, (l, t, r, b) = jpeg_bytes(store().image_path(meta["id"]),
                                        max_px=max_px, box=(x, y, w, h))
    except SnapNotFound:
        return [f"No snap {id!r}."]
    except ValueError as e:
        return [str(e)]
    return [f"snap {meta['id']} crop px ({l},{t})-({r},{b}) of "
            f"{meta['width']}x{meta['height']}", Image(data=data, format="jpeg")]


async def _wait(timeout_s: int, wait_for_note: bool) -> list:
    deadline = time.monotonic() + max(1, min(timeout_s, 900))
    await asyncio.to_thread(sync)
    latest = store().list(1)
    seen = latest[0]["id"] if latest else ""
    new = None
    while time.monotonic() < deadline:
        await asyncio.to_thread(sync)
        snaps = store().list(1)
        if snaps and snaps[0]["id"] > seen:
            new = store().get(snaps[0]["id"])
            if not (wait_for_note and new.get("pending")):
                break
        await asyncio.sleep(1.5 if Relay.from_config(store()) else 0.5)
    if new is None:
        return _note_relay([f"No new snap within {timeout_s}s."])
    new = store().get(new["id"])  # pick up the note if it just landed
    out: list = []
    for m in _batch_mates(new):
        out += _snap_content(m)
    return out


@mcp.tool()
async def wait_for_snap(timeout_s: int = 180, wait_for_note: bool = True) -> list:
    """Block until the user takes a new photo, then return it.

    Prefer request_photo, which also notifies their phone. With wait_for_note
    it also waits (within the timeout) until they finish or skip their note.
    """
    return await _wait(timeout_s, wait_for_note)


@mcp.tool()
async def request_photo(what: str = "", timeout_s: int = 300) -> list:
    """Ask the user for a photo: pushes a notification to their phone, shows
    `what` at the top of the capture page, and returns the photo(s) and their
    dictated note once they send it.

    `what` is a short instruction, e.g. "the hinge from the side, both parts
    in frame". Empty means "whatever you want to show me". To see motion or
    hear an explanation, ask for a video, e.g. "short video of the latch
    closing, talk through what's wrong"; it comes back as keyframes plus a
    transcript. They may send several photos/videos at once.
    """
    req = store().set_request(what or "Snap whatever you want to show Claude")
    relay = Relay.from_config(store())
    problem, pushed = None, 0
    if relay:
        try:
            pushed = relay.set_request(req)  # the phone app's own notification (Web Push)
        except RelayError as e:
            problem = f"relay unreachable ({e})"
    if not pushed:  # no installed app with notifications on: fall back to ntfy if set up
        ntfy = push(store(), req["text"])
        if ntfy:
            problem = problem or ("notifications aren't on: open shopcam from the Home Screen "
                                  "and tap Turn on" if relay else ntfy)
    try:
        out = await _wait(timeout_s, wait_for_note=True)
    finally:
        store().clear_request(req["id"])
        if relay:
            try:
                relay.clear_request(req["id"])
            except RelayError:
                pass
    if problem:
        out.insert(0, f"(No phone notification: {problem}. The request still "
                      "shows on the capture page.)")
    return out


# ---- measure mode ---------------------------------------------------------------

_ui_base: str | None = None


def ui_base() -> str:
    """Start the local measuring page (in this process) on first use."""
    global _ui_base
    if _ui_base:
        return _ui_base
    import socket
    import threading

    import uvicorn

    from .server import create_app

    port = None
    for p in range(8770, 8800):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", p))
                port = p
                break
            except OSError:
                continue
    if port is None:
        raise RuntimeError("no free port for the measuring page")
    server = uvicorn.Server(uvicorn.Config(create_app(store()), host="127.0.0.1", port=port,
                                           log_level="warning", access_log=False))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    _ui_base = f"http://127.0.0.1:{port}"
    return _ui_base


def _summary(snap_id: str) -> str:
    from .server import with_values
    c = store().calib(snap_id)
    ms = store().measurements(snap_id)
    items = with_values(ms["items"], c)
    cam = c["camera"]
    where = ("close-up from the dot grid; coords: mm, local to this photo, x right, y down"
             if c.get("mode") == "dots" else "mat coords: mm, x right, y down")
    lines = [f"measurements for snap {snap_id} (mat fit ±{c['rms_mm']:.2f} mm, camera "
             f"{cam['height_mm']:.0f} mm above the mat, tilt {cam['tilt_deg']}°; {where}):"]
    for m in items:
        v, h = m["value"], m.get("height") or 0
        at = f", {h} mm above the mat" if h else ""
        if "error" in v:
            lines.append(f"  {m['name']}: error {v['error']}")
        elif m["kind"] == "distance":
            snapped = "" if all(m.get("snapped", [True])) else " (an end didn't snap to an edge)"
            lines.append(f"  {m['name']}: {v['mm']:.2f} mm (distance{at}){snapped}")
        elif m["kind"] == "circle":
            cx, cy = v["center_mm"]
            lines.append(f"  {m['name']}: ⌀ {v['diameter_mm']:.2f} mm at ({cx:.2f}, {cy:.2f}) "
                         f"(circle fit rms {m.get('rms', 0):.3f} mm{at})")
        elif m["kind"] == "outline":
            w, hh = v["min_rect_mm"]
            r = f", corner radius {v['corner_radius_mm']:.1f} mm" if v.get("corner_radius_mm") else ""
            lines.append(f"  {m['name']}: outline {w:.2f} × {hh:.2f} mm{r}, "
                         f"{v['points']} points, {v['holes']} hole(s){at}; get_outline for the polygon")
            if v.get("raised"):
                lines.append(f"    ({m['name']} is raised: its side wall shows, so this is its top face, which "
                             f"reads ~{100 * 4 / cam['height_mm']:.1f}% big per 4 mm of thickness. Ask the "
                             "user for the thickness, or have them set h on the page.)")
        elif m["kind"] == "angle":
            lines.append(f"  {m['name']}: {v['deg']:.1f}°")
        elif m["kind"] == "note":
            x, y = m["point"]
            lines.append(f"  note pinned at ({x:.1f}, {y:.1f}): {m.get('note', '')}")
            continue
        if m.get("edited"):
            lines[-1] += " (adjusted by hand)"
        if m.get("note"):
            lines.append(f"    note: {m['note']}")
    if ms.get("note"):
        lines.append(f"  note from the user: {ms['note']}")
    missing = [t if isinstance(t, str) else t["name"] for t in ms["todo"]]
    missing = [n for n in missing if n not in {m["name"] for m in items}]
    if missing:
        lines.append("  not measured: " + ", ".join(missing))
    if not items:
        lines.append("  (none)")
    return "\n".join(lines)


@mcp.tool()
async def request_measurements(id: str = "latest", items: list[str] | None = None,
                               timeout_s: int = 900) -> list:
    """Measure a part photographed on the shopcam mat.

    Every part on the mat is measured automatically: outline (top face), size,
    corner radius, round holes (diameter + centre). The measuring page opens on
    the user's Mac with that filled in; they check it, fix or add anything, and
    Send. Returns the values in mm.

    items: optional extra things you need by name (short snake_case, e.g.
    ["slot_width", "boss_dia"]): they show as a checklist for the user to
    click. Leave it out for the automatic measurements alone.

    id: a snap id, "latest", or "new" to first ask their phone for a photo of
    the part on the mat.

    Small parts: on a v3 mat (dot grid in the white area) a close-up with no
    markers in frame works too, as long as dots show all around the part.
    Its coordinates are local to that photo.
    """
    if id == "new":
        got = await request_photo("Part flat in the white area of the mat, phone straight above, "
                                  "all markers in frame (small part: shoot close, dots all around it)", timeout_s=min(timeout_s, 600))
        if not any(isinstance(x, Image) for x in got):
            return got
        id = "latest"
    await asyncio.to_thread(sync)
    try:
        meta = store().get(id)
    except SnapNotFound:
        return [f"No snap {id!r}."]
    if not store().calib(meta["id"]):
        return [f"Snap {meta['id']} doesn't show the measuring mat (or too little of it), so it "
                "can't be measured. Ask for a new photo with request_measurements(id=\"new\"): "
                "part on the printed mat, shot from straight above, markers visible "
                "(or, on a v3 mat with dots, a close-up with dots all around the part). "
                "The mat PDF is at https://shopcam.dev."]
    snap_id = meta["id"]
    ms = store().measurements(snap_id)
    names = [t if isinstance(t, str) else t["name"] for t in ms["todo"]]
    for n in items or []:
        if n not in names:
            names.append(n)
    from .server import auto_fill
    ms = await asyncio.to_thread(auto_fill, store(), snap_id)
    store().save_measurements(snap_id, {**ms, "todo": [{"name": n} for n in names], "done": False})
    url = f"{ui_base()}/measure/{snap_id}"
    try:
        subprocess.run(["open", url], check=True, capture_output=True, timeout=10)
    except Exception:
        pass
    deadline = time.monotonic() + max(5, min(timeout_s, 3600))
    while time.monotonic() < deadline:
        if store().measurements(snap_id).get("done"):
            return [_summary(snap_id)]
        await asyncio.sleep(1.0)
    return [f"Not sent within {timeout_s}s. The page is still open at {url}; "
            "what's been measured so far:\n" + _summary(snap_id)]


@mcp.tool()
def get_measurements(id: str = "latest") -> list:
    """The measurements saved for a mat photo (values in mm)."""
    sync()
    try:
        meta = store().get(id)
    except SnapNotFound:
        return [f"No snap {id!r}."]
    if not store().calib(meta["id"]):
        return [f"Snap {meta['id']} isn't a measuring-mat photo."]
    return [_summary(meta["id"])]


@mcp.tool()
def get_outline(id: str, name: str) -> str:
    """An outline measurement as a polygon in mm, ready for build123d/OpenSCAD.

    Returned with y up and the origin at the outline's bottom-left (bounding
    box), so it can go straight into Polyline/polygon. Holes included.
    """
    import json

    import numpy as np

    from .mat import lift
    try:
        meta = store().get(id)
    except SnapNotFound:
        return f"No snap {id!r}."
    c = store().calib(meta["id"])
    m = next((x for x in store().measurements(meta["id"])["items"] if x["name"] == name), None)
    if not c or not m or m["kind"] != "outline":
        return f"No outline named {name!r} on snap {meta['id']}."
    h = m.get("height") or 0
    outer = np.array([lift(p, h, c["camera"]) for p in m["points"]])
    holes = [np.array([lift(p, h, c["camera"]) for p in hole]) for hole in m.get("holes", [])]
    x0, y1 = outer[:, 0].min(), outer[:, 1].max()
    flip = lambda a: np.c_[a[:, 0] - x0, y1 - a[:, 1]].round(3).tolist()  # noqa: E731
    out = {"name": name, "units": "mm", "origin": "bottom-left of bounding box, y up",
           "outer": flip(outer), "holes": [flip(hh) for hh in holes],
           "size": [round(float(np.ptp(outer[:, 0])), 3), round(float(np.ptp(outer[:, 1])), 3)]}
    return json.dumps(out)


def run() -> None:
    mcp.run()
