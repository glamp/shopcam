"""shopcam command line: serve | mcp | url | install-agent."""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
from pathlib import Path

DEFAULT_PORT = 8765
AGENT_LABEL = "com.shopcam.server"


def lan_urls(port: int) -> list[str]:
    urls = []
    try:
        host = subprocess.run(["scutil", "--get", "LocalHostName"],
                              capture_output=True, text=True).stdout.strip()
        if host:
            urls.append(f"http://{host}.local:{port}")
    except FileNotFoundError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the LAN interface
        urls.append(f"http://{s.getsockname()[0]}:{port}")
        s.close()
    except OSError:
        pass
    return urls or [f"http://localhost:{port}"]


def print_url(port: int) -> None:
    from .relay import Relay
    from .store import Store

    relay = Relay.from_config(Store())
    if relay:
        urls = [relay.page_url]
        print("Open on your iPhone (works on any network), then Share → Add to Home Screen:")
        print("The URL contains your relay token: treat it like a password.")
    else:
        urls = lan_urls(port)
        print("Open on your iPhone (same Wi-Fi), then Share → Add to Home Screen:")
    for u in urls:
        print("  ", u)
    try:
        import qrcode

        qr = qrcode.QRCode(border=1)
        qr.add_data(urls[-1])  # the IP works even when .local doesn't
        qr.print_ascii(invert=True)
    except Exception:
        pass


def cmd_serve(args) -> None:
    import uvicorn

    from .server import create_app

    print_url(args.port)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


def cmd_install_agent(args) -> None:
    """Keep the server running in the background (starts at login)."""
    exe = shutil.which("shopcam") or str(Path(sys.executable).parent / "shopcam")
    log = Path("~/shopcam/server.log").expanduser()
    log.parent.mkdir(parents=True, exist_ok=True)
    plist = Path(f"~/Library/LaunchAgents/{AGENT_LABEL}.plist").expanduser()
    plist.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>{AGENT_LABEL}</string>
  <key>ProgramArguments</key><array>
    <string>{exe}</string><string>serve</string><string>--port</string><string>{args.port}</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict></plist>
""")
    subprocess.run(["launchctl", "bootout", f"gui/{_uid()}", str(plist)],
                   capture_output=True)
    subprocess.run(["launchctl", "bootstrap", f"gui/{_uid()}", str(plist)], check=True)
    print(f"Installed {plist}; server running in the background (log: {log}).")
    print(f"Remove with: launchctl bootout gui/{_uid()} {plist} && rm {plist}")
    print_url(args.port)


def cmd_setup_notify(args) -> None:
    import secrets

    from .notify import DEFAULT_SERVER, phone_url, push
    from .store import Store

    store = Store()
    cfg = store.config()
    if args.new or not cfg.get("ntfy_topic"):
        cfg["ntfy_topic"] = "shopcam-" + secrets.token_urlsafe(12).replace("_", "").replace("-", "")
    cfg.setdefault("ntfy_server", DEFAULT_SERVER)
    cfg["page_url"] = lan_urls(args.port)[0]
    store.save_config(cfg)
    print("1. Install the free 'ntfy' app on your iPhone (App Store).")
    print("2. In the app tap +, and subscribe to this topic (server: ntfy.sh):\n")
    print("     " + cfg["ntfy_topic"] + "\n")
    print("   Treat the topic like a password: anyone who has it can read the pushes.")
    print("3. Tapping a notification opens the shopcam camera page"
          + (" (via the relay)." if "/t/" in (phone_url(store) or "") else f": {cfg['page_url']}"))
    problem = push(store, "shopcam is set up. Tap to open the camera page.",
                   title="shopcam test")
    print("\nSent a test notification." if not problem else f"\nTest push failed: {problem}")


HOSTED_RELAY = "https://relay.shopcam.dev"


def cmd_setup(args) -> None:
    """One step: get a private link on the shopcam relay and show it as a QR code."""
    import json
    import urllib.request

    from .relay import Relay, RelayError
    from .store import Store

    store = Store()
    cfg = store.config()
    if cfg.get("relay_url") and cfg.get("relay_token") and not args.new:
        print(f"Already set up with {cfg['relay_url']} (shopcam setup --new for a fresh link).\n")
        print_url(DEFAULT_PORT)
        return
    base = (args.relay or HOSTED_RELAY).rstrip("/")
    req = urllib.request.Request(f"{base}/api/new", data=b"", method="POST",
                                 headers={"User-Agent": "shopcam-cli"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            got = json.load(r)
    except Exception as e:
        raise SystemExit(f"Couldn't reach {base}: {e}")
    cfg.update(relay_url=base, relay_token=got["token"])
    store.save_config(cfg)
    (store.root / "relay_state.json").unlink(missing_ok=True)  # a new link starts a new history
    try:
        Relay.from_config(store)._json("GET", "api/request")
    except RelayError as e:
        raise SystemExit(f"Got a link but it doesn't answer: {e}")
    print("Your private shopcam link is ready.\n")
    print_url(DEFAULT_PORT)
    print("\nOn the iPhone: scan the QR, Share → Add to Home Screen, open shopcam from")
    print("the Home Screen and tap Turn on. Then in Claude Code:")
    print("  claude plugin marketplace add glamp/shopcam")
    print("  claude plugin install shopcam@shopcam")


def cmd_setup_relay(args) -> None:
    """Point the Mac at a deployed relay, making the token if needed.

    Prints the token so it can be stored as the Worker secret SHOPCAM_TOKEN.
    """
    import secrets

    from .relay import Relay, RelayError
    from .store import Store

    store = Store()
    cfg = store.config()
    if args.new_token or not cfg.get("relay_token"):
        cfg["relay_token"] = secrets.token_urlsafe(24)
    if args.url:
        cfg["relay_url"] = args.url.rstrip("/")
    store.save_config(cfg)
    if args.print_token:
        print(cfg["relay_token"])
        return
    if not cfg.get("relay_url"):
        print("Saved a token. Run again with the Worker URL once it's deployed.")
        return
    relay = Relay.from_config(store)
    try:
        relay._json("GET", "api/request")
        print(f"Relay OK: {cfg['relay_url']}")
    except RelayError as e:
        print(f"Relay not reachable with this token yet ({e}).")
        print("Set the Worker secret: shopcam setup-relay --print-token | "
              "(cd relay && npx wrangler secret put SHOPCAM_TOKEN)")
    print()
    print_url(DEFAULT_PORT)


def _uid() -> int:
    import os
    return os.getuid()


def cmd_mat(args) -> None:
    from . import mat
    out = args.output or f"shopcam-mat-{args.paper}.pdf"
    mat.save_pdf(out, args.paper)
    print(f"Wrote {out}. Print at 100% / actual size, then check the black bar "
          "with calipers: it should read 100.0 mm (if not: shopcam mat-scale <reading>).")


def cmd_mat_scale(args) -> None:
    from .store import Store
    st = Store()
    cfg = st.config()
    if args.reading is None:
        print(f"mat scale: {cfg.get('mat_scale', 1.0)} (check bar reads {100 * cfg.get('mat_scale', 1.0):.2f} mm)")
        return
    if not 90 <= args.reading <= 110:
        raise SystemExit("Expected the caliper reading of the 100 mm bar, e.g. 99.6")
    cfg["mat_scale"] = round(args.reading / 100, 5)
    st.save_config(cfg)
    n = 0
    for m in st.list(10_000):
        if m.get("mat"):
            st.recalibrate(m["id"])
            n += 1
    print(f"Saved: the printed mat is {args.reading:.2f}% of nominal. Re-read {n} mat photo(s).")


def cmd_measure(args) -> None:
    import subprocess
    import threading

    import uvicorn

    from .server import create_app
    from .store import Store
    st = Store()
    meta = st.get(args.id)
    if not st.calib(meta["id"]):
        raise SystemExit(f"Snap {meta['id']} doesn't show the measuring mat.")
    url = f"http://127.0.0.1:{args.port}/measure/{meta['id']}"
    print(f"Measuring {meta['id']} at {url} (Ctrl-C to stop)")
    threading.Timer(1.0, lambda: subprocess.run(["open", url])).start()
    uvicorn.run(create_app(st), host="127.0.0.1", port=args.port, log_level="warning")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="shopcam")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the phone capture page")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.set_defaults(func=cmd_serve)

    m = sub.add_parser("mcp", help="run the MCP server on stdio (for Claude Code)")
    m.set_defaults(func=lambda a: __import__("shopcam.mcp_server").mcp_server.run())

    u = sub.add_parser("url", help="print the phone URL + QR code")
    u.add_argument("--port", type=int, default=DEFAULT_PORT)
    u.set_defaults(func=lambda a: print_url(a.port))

    i = sub.add_parser("install-agent", help="run the server at login (launchd)")
    i.add_argument("--port", type=int, default=DEFAULT_PORT)
    i.set_defaults(func=cmd_install_agent)

    o = sub.add_parser("open", help="open the last N photos in Preview")
    o.add_argument("n", nargs="?", type=int, default=1)
    o.set_defaults(func=lambda a: print(__import__("shopcam.mcp_server").mcp_server.show_snaps(a.n)))

    n = sub.add_parser("setup-notify", help="set up phone notifications (ntfy)")
    n.add_argument("--port", type=int, default=DEFAULT_PORT)
    n.add_argument("--new", action="store_true", help="make a new topic")
    n.set_defaults(func=cmd_setup_notify)

    su = sub.add_parser("setup", help="get your private link (hosted relay) and a QR for your phone")
    su.add_argument("--new", action="store_true", help="replace the current link with a new one")
    su.add_argument("--relay", help=f"relay to sign up on (default {HOSTED_RELAY})")
    su.set_defaults(func=cmd_setup)

    r = sub.add_parser("setup-relay", help="use your own self-hosted relay")
    r.add_argument("url", nargs="?", help="Worker URL, e.g. https://shopcam-relay.<you>.workers.dev")
    r.add_argument("--new-token", action="store_true")
    r.add_argument("--print-token", action="store_true", help="print the token only")
    r.set_defaults(func=cmd_setup_relay)

    mt = sub.add_parser("mat", help="write the printable measuring mat (PDF)")
    mt.add_argument("--paper", choices=["letter", "a4"], default="letter")
    mt.add_argument("-o", "--output")
    mt.set_defaults(func=cmd_mat)

    ms = sub.add_parser("mat-scale", help="correct for a printer that scaled the mat")
    ms.add_argument("reading", nargs="?", type=float, help="calipers across the 100 mm bar, e.g. 99.6")
    ms.set_defaults(func=cmd_mat_scale)

    me = sub.add_parser("measure", help="open the measuring page for a mat photo")
    me.add_argument("id", nargs="?", default="latest")
    me.add_argument("--port", type=int, default=8770)
    me.set_defaults(func=cmd_measure)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
