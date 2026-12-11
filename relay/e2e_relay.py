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

def post_photo(request_id=None):
    boundary = "XyZ"; data = phone_jpeg()
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="IMG_1.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode(), data, b"\r\n"]
    for k, v in {"pending": "true", **({"request_id": request_id} if request_id else {})}.items():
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
    local = sorted(os.listdir(os.environ["SHOPCAM_HOME"] + "/snaps"))
    meta = json.load(open(os.environ["SHOPCAM_HOME"] + f"/snaps/{local[0]}/meta.json"))
    print("local snaps:", len(local), "first:", meta["width"], "x", meta["height"], "relay_id:", meta["relay_id"])
asyncio.run(main())
