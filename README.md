# shopcam

**https://shopcam.dev**

Get photos from your iPhone into Claude Code. Snap a photo, dictate a note, and Claude sees both.

- **`/shopcam:takephoto [what]`**: pushes a notification to your phone ("Claude wants a photo: hinge from the side"). Tap it, shoot, dictate a note, and hit Send. Claude was waiting and picks it up right away.
- **`/shopcam:lastphoto [N]`**: Claude looks at the last photo, or the last N, with their notes.
- **`/shopcam:showphotos [N]`**: opens them in Preview on your Mac so you can check they're the right ones. You can also run `shopcam open 3` from a terminal.
- You can also just snap something from the home-screen icon, then tell Claude "see the last photo."

The phone talks to a small Cloudflare Worker (`relay/`), so it works from any network, including cellular. The Mac pulls new photos into `~/shopcam/snaps/`, and the relay drops its copies after 7 days. The token in the phone URL is the only key, so treat that URL like a password. Without a relay, the same page runs on your LAN with `shopcam serve`.

## Setup (once)

```sh
# 1. Get the code and install the CLI (editable, so code changes apply without reinstalling)
git clone https://github.com/glamp/shopcam && cd shopcam
uv tool install --editable .

# 2. Deploy the relay to your Cloudflare account
cd relay && npm install
npx wrangler login
npx wrangler r2 bucket create shopcam-snaps
npx wrangler r2 bucket lifecycle add shopcam-snaps expire-7d --expire-days 7 -y
npx wrangler deploy            # prints https://shopcam-relay.<you>.workers.dev
shopcam setup-relay --print-token | npx wrangler secret put SHOPCAM_TOKEN
shopcam setup-relay https://shopcam-relay.<you>.workers.dev   # checks it, prints phone URL + QR

cd ..

# 3. The Claude Code plugin (slash commands + MCP server)
claude plugin marketplace add "$PWD"
claude plugin install shopcam@shopcam
```

On the iPhone, open the URL `shopcam url` prints, use **Share → Add to Home Screen**, then open shopcam from the Home Screen and tap **Turn on** for notifications (iOS 16.4+ Web Push, sent by the relay). `shopcam setup-notify` (the ntfy app) still works as a fallback.

## How it works

- The phone page (`src/shopcam/static/index.html`) is served by the relay Worker (`relay/src/worker.js`, R2 storage). A local fallback, `shopcam serve`, runs a FastAPI server on port 8765. Photos upload as soon as you take them, and the note follows when you hit Send, so dictating doesn't slow the upload.
- `shopcam mcp` is an MCP server (stdio). Before answering, it syncs new photos from the relay into `~/shopcam`. Its tools are `list_snaps`, `get_snap`, `get_recent`, `show_snaps`, `get_image_crop` (full-resolution zoom), `wait_for_snap` and `request_photo`.
- `request_photo` posts the request to the relay, has the relay send a Web Push to the phone app (falling back to ntfy if no phone has notifications on), and waits for the next photo and its note. The phone page polls the request and shows it at the top.

## Landing page

`site/public/` is a static page (no build step), served by a static-assets Worker. Deploy with `cd site && npx wrangler deploy`.

## Dev

```sh
uv run pytest
uv run shopcam serve --port 8799
# relay end-to-end (local wrangler dev, no Cloudflare): see the header of relay/e2e_relay.py
```

## Measure mode

Print the mat (`shopcam mat`, or the PDFs on https://shopcam.dev), lay the part in the white area, and shoot from straight above with the markers in frame. Any photo that shows the mat is recognised as it syncs to your Mac and flattened to a true top view at 20 px/mm (`flat.jpg` next to the photo).

- **`/shopcam:measure foot_length pin_hole`** (or Claude calling `request_measurements`) opens the measuring page on your Mac with that checklist. You get Distance (ends snap to the edge), Diameter (circle fit on about 180 edge points), Outline (traces the part, holes included) and Angle. Then hit Send.
- Edges raised off the paper: set "height above mat" and it corrects the parallax using the camera height found from the photo.
- `get_outline` returns a polygon in mm (y up, origin bottom-left), ready for build123d or OpenSCAD.
- Check your print: calipers across the black bar should read 100.0 mm. If not, run `shopcam mat-scale 99.6`, which corrects all mat photos.
- `shopcam measure [id]` opens the page without Claude.

On synthetic photos (perspective, blur, noise, clicks about 1 mm off) the error is ≤ 0.05 mm. Real photos add lens distortion and shadows, so the target is ±0.2 mm. Dark parts on the white mat measure best.
