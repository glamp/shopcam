"""Phone push via ntfy (https://ntfy.sh): free iOS app, no account.

iOS only allows web push for HTTPS sites; the capture page is plain HTTP on
the LAN, so pushes go through the ntfy app instead. Tapping the notification
opens the capture page.

Config lives in ~/shopcam/config.json:
    ntfy_topic   random, unguessable; set by `shopcam setup-notify`
    ntfy_server  default https://ntfy.sh
    page_url     what the notification opens (the Mac's LAN URL)
"""

from __future__ import annotations

import urllib.request

from .store import Store

DEFAULT_SERVER = "https://ntfy.sh"


def phone_url(store: Store) -> str | None:
    """The page the phone should open: the relay if set up, else the LAN page."""
    from .relay import Relay

    relay = Relay.from_config(store)
    return relay.page_url if relay else store.config().get("page_url")


def push(store: Store, message: str, title: str = "Claude wants a photo") -> str | None:
    """Send a push. Returns None on success, else a reason it didn't go out."""
    cfg = store.config()
    topic = cfg.get("ntfy_topic")
    if not topic:
        return "notifications aren't set up (run: shopcam setup-notify)"
    server = cfg.get("ntfy_server", DEFAULT_SERVER).rstrip("/")
    headers = {"Title": title, "Tags": "camera", "Priority": "high"}
    click = phone_url(store)
    if click:
        headers["Click"] = click
    req = urllib.request.Request(f"{server}/{topic}", data=message.encode(),
                                 headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read()
    except Exception as e:
        return f"push failed: {e}"
    return None
