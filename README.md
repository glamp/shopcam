# shopcam

**https://shopcam.dev**

Get photos from your iPhone into Claude Code. Snap a photo, dictate a note, and Claude sees both.

- **`/shopcam:takephoto [what]`**: pushes a notification to your phone ("Claude wants a photo: hinge from the side"). Tap it, shoot, dictate a note, and hit Send. Claude was waiting and picks it up right away.
- **`/shopcam:lastphoto [N]`**: Claude looks at the last photo, or the last N, with their notes.
- **`/shopcam:showphotos [N]`**: opens them in Preview on your Mac so you can check they're the right ones. You can also run `shopcam open 3` from a terminal.
- You can also just snap something from the home-screen icon, then tell Claude "see the last photo."
- **Several shots, and video.** After a shot, **+ Photo**, **+ Video** and **+ Library** add more to the same send (one note for all). A video, up to about 3 minutes, reaches Claude as keyframes picked where the picture changes, plus a timestamped transcript of what you said. Claude can pull any other moment with `get_video_frame`.

The phone talks to a small relay (a Cloudflare Worker, `relay/`), so it works from any network, including cellular. The Mac pulls new photos into `~/shopcam/snaps/`, and the relay drops its copies after 7 days.

## Setup (once, about 2 minutes)

```sh
uv tool install git+https://github.com/glamp/shopcam   # 1. install
shopcam setup                                           # 2. your private link + a QR for your phone
claude plugin marketplace add glamp/shopcam             # 3. add it to Claude Code
claude plugin install shopcam@shopcam
```

On the iPhone, scan the QR, use **Share → Add to Home Screen**, then open shopcam from the Home Screen and tap **Turn on** for notifications (Web Push, iOS 16.4+). `shopcam url` shows the link and QR again.

`shopcam setup` signs you up on the shared relay at `relay.shopcam.dev`. There's no account: you get a random 192-bit token, and the link that contains it is the only key, so treat it like a password. The relay only stores a hash of the token, keeps photos for 7 days, and the Mac keeps its own copies.

## Self-hosting

The relay is one Cloudflare Worker (`relay/`), using R2 for storage and Workers AI for dictation, and it fits in Cloudflare's free tier. To run your own instead of using `relay.shopcam.dev`:

```sh
git clone https://github.com/glamp/shopcam && cd shopcam
uv tool install --editable .
cd relay && npm install && npx wrangler login
npx wrangler r2 bucket create shopcam-snaps
npx wrangler r2 bucket lifecycle add shopcam-snaps photos-7d snaps/ --expire-days 7 -y
npx wrangler r2 bucket lifecycle add shopcam-snaps meta-7d meta/ --expire-days 7 -y
npx wrangler r2 bucket lifecycle add shopcam-snaps uploads-1d --abort-multipart-days 1 -y
npx wrangler deploy            # prints https://shopcam-relay.<you>.workers.dev
shopcam setup-relay --print-token | npx wrangler secret put SHOPCAM_TOKEN
shopcam setup-relay https://shopcam-relay.<you>.workers.dev   # checks it, prints phone URL + QR
cd ..
claude plugin marketplace add "$PWD" && claude plugin install shopcam@shopcam
```

Sign-up stays off on a self-hosted relay (`OPEN_SIGNUP = "0"` in `wrangler.toml`); it only answers to your `SHOPCAM_TOKEN`. To run the hosted relay itself: `npx wrangler deploy --domain relay.shopcam.dev --var OPEN_SIGNUP:1`. Without any relay, `shopcam serve` runs the phone page on your LAN.

## How it works

- The phone page (`src/shopcam/static/index.html`) is served by the relay Worker (`relay/src/worker.js`, R2 storage). A local fallback, `shopcam serve`, runs a FastAPI server on port 8765. Photos upload as soon as you take them, and the note follows when you hit Send, so dictating doesn't slow the upload.
- `shopcam mcp` is an MCP server (stdio). Before answering, it syncs new photos from the relay into `~/shopcam`. Its tools are `list_snaps`, `get_snap`, `get_recent`, `show_snaps`, `get_image_crop` (full-resolution zoom), `get_video_frame`, `wait_for_snap` and `request_photo`.
- Videos upload to the relay in 20 MB parts (R2 multipart, 500 MB max), and the phone makes the thumbnail. On sync the Mac picks up to 16 keyframes with ffmpeg (bundled through `imageio-ffmpeg`), extracts the audio and has the relay's Whisper transcribe it. Without a relay it falls back to `whisper-cli` if that's installed (`brew install whisper-cpp`, model at `~/.recording-to-prompt/models/ggml-base.bin` or `$WHISPER_MODEL`).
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
- **Small parts: shoot close.** The v3 mat has a fine dot grid (5 mm pitch) across the white area. A close-up with no markers in frame is still measured: the dots give the scale and perspective. Keep dots all around the part (at least 20 in frame) and the part in focus. A close-up's coordinates are local to that photo, and set heights matter more this near. Older v1/v2 mats need the markers in frame.

On synthetic photos (perspective, blur, noise, clicks about 1 mm off) the error is ≤ 0.05 mm. Real photos add lens distortion and shadows, so the target is ±0.2 mm. Dark parts on the white mat measure best.
