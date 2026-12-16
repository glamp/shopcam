"""Pull photos from the Cloudflare relay (relay/) into the local store.

The phone uploads to the relay from any network. The Mac polls it, copies new
photos into ~/shopcam/snaps, and keeps notes in step while they're still
being dictated. Everything after the sync works on local files.

Config (~/shopcam/config.json): relay_url, relay_token.
State (~/shopcam/relay_state.json): cursor (newest relay id seen) and the relay
ids still pending, mapped to their local ids.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request

from .store import Store


ZERO_ID = "00000000-000000000-0000"  # sorts before every relay id


class RelayError(Exception):
    pass


class Relay:
    def __init__(self, store: Store, url: str, token: str, timeout: float = 10):
        self.store = store
        self.base = f"{url.rstrip('/')}/t/{token}/"
        self.timeout = timeout
        self.state_file = store.root / "relay_state.json"

    @classmethod
    def from_config(cls, store: Store) -> "Relay | None":
        cfg = store.config()
        if cfg.get("relay_url") and cfg.get("relay_token"):
            return cls(store, cfg["relay_url"], cfg["relay_token"])
        return None

    @property
    def page_url(self) -> str:
        return self.base

    # ---- http ------------------------------------------------------------

    def _call(self, method: str, path: str, body: dict | None = None) -> bytes:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": "shopcam"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise RelayError(f"{method} {path}: HTTP {e.code}") from e
        except OSError as e:
            raise RelayError(f"{method} {path}: {e}") from e

    def _json(self, method: str, path: str, body: dict | None = None):
        return json.loads(self._call(method, path, body))

    def _download(self, path: str, dest_dir) -> str:
        """Stream a (possibly large) file to a temp file in dest_dir; returns its path."""
        req = urllib.request.Request(self.base + path, headers={"User-Agent": "shopcam"})
        fd, tmp = tempfile.mkstemp(dir=dest_dir, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f, urllib.request.urlopen(req, timeout=120) as r:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except urllib.error.HTTPError as e:
            os.unlink(tmp)
            raise RelayError(f"GET {path}: HTTP {e.code}") from e
        except OSError as e:
            os.unlink(tmp)
            raise RelayError(f"GET {path}: {e}") from e
        return tmp

    # ---- transcription (Workers AI Whisper) ----------------------------------

    def transcribe(self, audio: bytes) -> dict:
        """mp3 bytes in, {text, segments} out."""
        req = urllib.request.Request(self.base + "api/transcribe?segments=1", data=audio, method="POST",
                                     headers={"Content-Type": "audio/mpeg", "User-Agent": "shopcam"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RelayError(f"transcribe: HTTP {e.code}") from e
        except OSError as e:
            raise RelayError(f"transcribe: {e}") from e

    # ---- requests (Claude → phone) -----------------------------------------

    def set_request(self, req: dict) -> int:
        """Post Claude's request; the relay pushes it to the phone app. Returns how many phones got it."""
        r = self._json("PUT", "api/request", {"id": req["id"], "text": req["text"]})
        return int((r or {}).get("pushed", 0)) if isinstance(r, dict) else 0

    def clear_request(self, req_id: str) -> None:
        self._call("DELETE", f"api/request?id={req_id}")

    # ---- sync (phone → Mac) ----------------------------------------------

    def _state(self) -> dict:
        try:
            return json.loads(self.state_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {"cursor": None, "pending": {}}

    def _save(self, state: dict) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(self.state_file)

    def sync(self) -> list[str]:
        """Copy new relay photos locally and refresh pending notes.

        Returns the local ids that were added or changed.
        """
        state = self._state()
        changed: list[str] = []

        # The relay only keeps a week, so the first sync just imports all of it.
        metas = self._json("GET", f"api/snaps?since={state['cursor'] or ZERO_ID}")

        for m in metas:  # oldest first
            common = dict(note=m.get("note", ""), pending=m.get("pending", False),
                          batch=m.get("batch"), created_ts=m.get("created_ts"),
                          relay_id=m["id"], request_text=m.get("request"))
            if m.get("kind") == "video":
                tmp = self._download(f"snaps/{m['id']}/video", self.store.root)
                try:
                    local = self.store.add_video(tmp, m.get("filename") or "video.mov",
                                                 transcriber=self.transcribe, **common)
                except ValueError:  # undecodable: skip it rather than retry forever
                    state["cursor"] = m["id"]
                    self._save(state)
                    continue
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
            else:
                data = self._call("GET", f"snaps/{m['id']}/image.jpg")
                local = self.store.add(data, m.get("filename") or "photo.jpg", **common)
            changed.append(local["id"])
            if local["pending"]:
                state["pending"][m["id"]] = local["id"]
            state["cursor"] = m["id"]
            self._save(state)  # after each one, so a crash doesn't re-import

        for relay_id, local_id in list(state["pending"].items()):
            try:
                m = self._json("GET", f"api/snaps/{relay_id}")
            except RelayError:
                state["pending"].pop(relay_id)  # expired or deleted on the relay
                continue
            local = self.store.get(local_id)
            if m.get("note", "") != local["note"] or m.get("pending") != local["pending"]:
                self.store.update(local_id, note=m.get("note", ""), pending=m.get("pending"))
                changed.append(local_id)
            if not m.get("pending"):
                state["pending"].pop(relay_id)
        self._save(state)
        return changed
