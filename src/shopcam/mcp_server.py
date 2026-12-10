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

INSTRUCTIONS = """\
shopcam: photos the user takes on their iPhone, usually of physical parts
(3D prints, hardware, fixtures), each with an optional dictated note.
"see the latest photo" / "I just sent a pic" → get_snap("latest").
Need the user to show you something → request_photo("what to shoot"): it
pushes a notification to their phone and returns the photo once taken.
Need detail (a gap, a thread, a label) → get_image_crop on that region.
Notes come from iOS dictation, so expect speech-to-text slips.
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
    return (f"snap {meta['id']} taken {meta['created']}, "
            f"{meta['width']}x{meta['height']} px{status}{batch}{asked}\nnote: {note}")


def _snap_content(meta: dict, max_px: int = CLAUDE_MAX_PX) -> list:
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

    Photos uploaded together (several picked from the library at once) share a
    batch and one note; with include_batch, all of them come back together.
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
        out += _snap_content(m, max_px=max_px)
    return _note_relay(out)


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
    in frame". Empty means "whatever you want to show me".
    """
    req = store().set_request(what or "Snap whatever you want to show Claude")
    relay = Relay.from_config(store())
    problem = None
    if relay:
        try:
            relay.set_request(req)
        except RelayError as e:
            problem = f"relay unreachable ({e})"
    problem = push(store(), req["text"]) or problem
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


def run() -> None:
    mcp.run()
