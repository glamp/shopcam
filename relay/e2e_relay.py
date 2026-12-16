# End-to-end: wrangler dev relay + real MCP server + a simulated phone.
#   cd relay && echo SHOPCAM_TOKEN=e2e-test-token-0123456789abcdef > .dev.vars && npx wrangler dev --port 8788
#   SHOPCAM_HOME=$(mktemp -d) sh -c 'echo {\"relay_url\":\"http://localhost:8788\",\"relay_token\":\"e2e-test-token-0123456789abcdef\"} > $SHOPCAM_HOME/config.json && uv run python relay/e2e_relay.py'
import asyncio, io, json, os, sys, threading, time, urllib.request
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
B = "http://localhost:8788/t/e2e-test-token-0123456789abcdef/"

def phone_jpeg():  # landscape pixels + EXIF "rotate 90" like an upright iPhone shot
    buf = io.BytesIO(); ex = Image.Exif(); ex[0x0112] = 6
    Image.new("RGB", (4032, 3024), "orange").save(buf, "JPEG", exif=ex); return buf.getvalue()

def post_photo(request_id=None, batch=None):
    boundary = "XyZ"; data = phone_jpeg()
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="IMG_1.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode(), data, b"\r\n"]
    for k, v in {"pending": "true", **({"request_id": request_id} if request_id else {}),
                 **({"batch": batch} if batch else {})}.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f"--{boundary}--\r\n".encode())
    r = urllib.request.Request(B + "api/snaps", data=b"".join(parts), method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(r))

def patch(i, note):
    r = urllib.request.Request(B + f"api/snaps/{i}", data=json.dumps({"note": note, "pending": False}).encode(),
        method="PATCH", headers={"Content-Type": "application/json"}); urllib.request.urlopen(r).read()

def phone():  # waits for Claude's request like the page does, then shoots + dictates slowly
    for _ in range(100):
        req = json.load(urllib.request.urlopen(B + "api/request"))
        if req: break
        time.sleep(0.2)
    print("phone saw request:", req.get("text"))
    m = post_photo(req["id"]); time.sleep(4); patch(m["id"], "these two parts didn't rotate the way we thought")

def big_video():  # ~45 MB, 8 s: noisy test pattern at a high bitrate, with a tone
    from shopcam.video import ffmpeg_exe
    import subprocess, tempfile
    out = os.path.join(tempfile.mkdtemp(), "IMG_9.MOV")
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:d=8:r=30",
        "-f", "lavfi", "-i", "sine=frequency=300:duration=8", "-vf", "noise=alls=60:allf=t",
        "-c:v", "libx264", "-b:v", "45M", "-maxrate", "45M", "-bufsize", "10M", "-c:a", "aac", "-shortest", out], check=True)
    return open(out, "rb").read()

def small_jpeg():
    buf = io.BytesIO(); Image.new("RGB", (320, 180), "teal").save(buf, "JPEG"); return buf.getvalue()

def jcall(method, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    r = urllib.request.Request(B + path, data=data, method=method,
        headers={"Content-Type": "application/octet-stream" if raw is not None else "application/json"})
    return json.load(urllib.request.urlopen(r))

async def video_case(s):
    data = big_video(); print(f"video: {len(data)/1e6:.1f} MB")
    up = jcall("POST", "api/uploads", {"filename": "IMG_9.MOV", "type": "video/quicktime", "size": len(data), "batch": "bv"})
    n, size, parts = 1, up["part_size"], []
    for off in range(0, len(data), size):
        parts.append(jcall("PUT", f"api/uploads/{up['upload']}/parts/{n}", raw=data[off:off + size])); n += 1
        if n == 2:  # a photo of the same batch lands, and the Mac syncs, mid-upload
            ph = post_photo(batch="bv"); patch(ph["id"], "latch, photo + video")
            await s.call_tool("list_snaps", {"limit": 1})
    jcall("PUT", f"api/uploads/{up['upload']}/poster", raw=small_jpeg())
    m = jcall("POST", f"api/uploads/{up['upload']}/complete", {"parts": parts, "pending": True})
    print("video meta:", m["id"], m["kind"], m["size"], "parts:", len(parts))
    patch(m["id"], "latch, photo + video")
    print("thumb (poster) bytes:", len(urllib.request.urlopen(B + f"snaps/{m['id']}/thumb.jpg").read()))
    res = await s.call_tool("get_snap", {"id": "latest"})
    texts = [c.text for c in res.content if c.type == "text"]
    print("get_snap latest:", sum(c.type == "image" for c in res.content), "images")
    for t in texts:
        if "video" in t or "transcript" in t: print("  ", t.replace("\n", "\n   "))
    assert any("video 8.0 s" in t for t in texts), "video didn't sync"
    assert any("3024x4032 px" in t and "note: latch" in t for t in texts), "batch photo missing"

async def main():
    p = StdioServerParameters(command="uv", args=["run", "shopcam", "mcp"], env=dict(os.environ))
    async with stdio_client(p) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        threading.Thread(target=phone).start()
        t = time.time()
        res = await s.call_tool("request_photo", {"what": "hinge from the side", "timeout_s": 60})
        print(f"request_photo returned after {time.time()-t:.1f}s")
        for c in res.content:
            print("  ", c.text if c.type == "text" else f"[{c.type} {c.mime_type}]")
        print("relay request cleared:", json.load(urllib.request.urlopen(B + "api/request")) == {})
        m = post_photo(); patch(m["id"], "second one, no request")
        res = await s.call_tool("get_recent", {"n": 2})
        print("get_recent:", [c.text.splitlines()[-1] if c.type == "text" else c.type for c in res.content])
        await video_case(s)
    local = sorted(os.listdir(os.environ["SHOPCAM_HOME"] + "/snaps"))
    meta = json.load(open(os.environ["SHOPCAM_HOME"] + f"/snaps/{local[0]}/meta.json"))
    print("local snaps:", len(local), "first:", meta["width"], "x", meta["height"], "relay_id:", meta["relay_id"])
asyncio.run(main())
