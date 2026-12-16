// shopcam relay: lets the phone send photos to the Mac from any network.
//
// Each person has a private token; everything of theirs lives under
// /t/<token>/, so the token in the URL is the only credential. The phone's Home
// Screen app keeps that URL, and the Mac's MCP server polls the same API. The
// phone page is the same index.html the local server serves; it uses relative
// paths, so it works under either prefix.
//
// Tokens: POST /api/new makes one (when OPEN_SIGNUP is "1", as on
// relay.shopcam.dev), and SHOPCAM_TOKEN, if set, is the self-hoster's own.
// The relay never stores tokens, only tid = first 32 hex of SHA-256(token).
//
// R2 layout (bucket binding SNAPS):
//   snaps/<tid>/<id>.jpg       the upload as sent            } expire after 7 days
//   snaps/<tid>/v-<key>.<ext>  a video (meta.key), sent in parts } (lifecycle
//   snaps/<tid>/v-<key>.poster.jpg  its thumbnail, made on the phone } rules)
//   meta/<tid>/<id>.json       note, pending, batch, request }
//   user/<tid>/uploads/<key>.json  a video upload in progress
//   user/<tid>/account.json    {created} — the token is valid
//   user/<tid>/request.json    what Claude is currently asking for, if anything
//   user/<tid>/subs.json       Web Push subscriptions of their phone app(s)
//   cfg/vapid.json             the VAPID key pair, made on first use
// Ids sort by time (UTC ms), so "newer than X" is an R2 startAfter listing.
// A video gets its id when its upload completes (not when it starts), so a
// photo sent meanwhile can't move the Mac's cursor past it.

import PAGE from "../../src/shopcam/static/index.html";
import ICON from "../../src/shopcam/static/icon-tape.png";
import MANIFEST from "../../src/shopcam/static/manifest.webmanifest";
import SW from "../../src/shopcam/static/sw.js";
import { sendPush, vapidKeys } from "./webpush.js";

const MAX_BYTES = 40 * 1024 * 1024;
const MAX_VIDEO = 500 * 1024 * 1024;
const PART_SIZE = 20 * 1024 * 1024; // R2 wants every part but the last the same size, ≥ 5 MB
const MAX_PART = 25 * 1024 * 1024;
const VIDEO_EXT = { "video/quicktime": ".mov", "video/mp4": ".mp4", "video/x-m4v": ".m4v" };

function videoExt(filename, type) {
  const m = /\.(mov|mp4|m4v)$/i.exec(filename || "");
  return m ? "." + m[1].toLowerCase() : VIDEO_EXT[type] || ".mov";
}

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
  });

function timingSafeEqual(a, b) {
  const enc = new TextEncoder();
  const x = enc.encode(a), y = enc.encode(b);
  if (x.length !== y.length) return false;
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

function newId(now) {
  const d = new Date(now);
  const p = (n, w = 2) => String(n).padStart(w, "0");
  const stamp = `${d.getUTCFullYear()}${p(d.getUTCMonth() + 1)}${p(d.getUTCDate())}-` +
    `${p(d.getUTCHours())}${p(d.getUTCMinutes())}${p(d.getUTCSeconds())}${p(d.getUTCMilliseconds(), 3)}`;
  const rand = [...crypto.getRandomValues(new Uint8Array(2))].map((b) => b.toString(16).padStart(2, "0")).join("");
  return `${stamp}-${rand}`;
}

const validId = (id) => /^[0-9]{8}-[0-9]{9}-[0-9a-f]{4}$/.test(id);

async function tidOf(token) {
  const h = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(token)));
  return [...h.slice(0, 16)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

const known = new Set(); // tids seen valid in this isolate

async function validTenant(env, token) {
  if (!/^[A-Za-z0-9_-]{20,64}$/.test(token)) return null;
  const tid = await tidOf(token);
  if (known.has(tid)) return tid;
  const owner = env.SHOPCAM_TOKEN && timingSafeEqual(token, env.SHOPCAM_TOKEN);
  if (owner || (await env.SNAPS.head(`user/${tid}/account.json`))) {
    known.add(tid);
    return tid;
  }
  return null;
}

async function limited(binding, key) {
  if (!binding) return false;
  try { return !(await binding.limit({ key })).success; } catch { return false; }
}

async function readMeta(env, t, id) {
  const obj = await env.SNAPS.get(`meta/${t}/${id}.json`);
  return obj ? obj.json() : null;
}

async function listMetas(env, t, { since, limit }) {
  // Newest `limit` metas, or every meta with id > since, oldest first.
  let keys = [], cursor;
  do {
    const page = await env.SNAPS.list({
      prefix: `meta/${t}/`, cursor,
      ...(since && !cursor ? { startAfter: `meta/${t}/${since}.json` } : {}),
    });
    keys.push(...page.objects.map((o) => o.key));
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  if (!since) keys = keys.slice(-limit);
  const metas = await Promise.all(keys.map((k) => env.SNAPS.get(k).then((o) => o && o.json())));
  return metas.filter(Boolean);
}

const WHISPER = "@cf/openai/whisper-large-v3-turbo";
const MAX_AUDIO = 8 * 1024 * 1024;

function base64(buf) {
  let s = "";
  for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000));
  return btoa(s);
}

async function loadSubs(env, t) {
  const obj = await env.SNAPS.get(`user/${t}/subs.json`);
  return obj ? obj.json() : [];
}

// Push to every phone of this person. Returns how many accepted it.
async function pushAll(env, t, message) {
  const subs = await loadSubs(env, t);
  if (!subs.length) return 0;
  const keys = await vapidKeys(env.SNAPS);
  const status = await Promise.all(subs.map((s) => sendPush(s, message, keys).catch(() => 0)));
  const alive = subs.filter((_, i) => status[i] !== 404 && status[i] !== 410);
  if (alive.length !== subs.length) await env.SNAPS.put(`user/${t}/subs.json`, JSON.stringify(alive));
  return status.filter((c) => c >= 200 && c < 300).length;
}

async function handleApi(request, env, path, t) {
  const method = request.method;
  const write = method !== "GET" && method !== "HEAD";
  if (write && (await limited(env.WRITE_LIMIT, t))) return json({ error: "slow down" }, 429);

  if (path === "api/config" && method === "GET") {
    return json({ transcribe: !!env.AI, push: true, chunked: true, part_size: PART_SIZE, max_video: MAX_VIDEO });
  }

  if (path === "api/push/key" && method === "GET") {
    return json({ publicKey: (await vapidKeys(env.SNAPS)).publicKey });
  }
  if (path === "api/push/subscribe" && method === "POST") {
    const sub = await request.json();
    if (!sub?.endpoint?.startsWith("https://") || !sub.keys?.p256dh || !sub.keys?.auth) return json({ error: "bad subscription" }, 400);
    const subs = (await loadSubs(env, t)).filter((s) => s.endpoint !== sub.endpoint);
    subs.push({ endpoint: sub.endpoint, keys: { p256dh: sub.keys.p256dh, auth: sub.keys.auth }, added: Date.now() });
    await env.SNAPS.put(`user/${t}/subs.json`, JSON.stringify(subs.slice(-10)));
    return json({ ok: true, devices: Math.min(subs.length, 10) });
  }
  if (path === "api/push/test" && method === "POST") {
    const sent = await pushAll(env, t, { title: "shopcam", body: "Notifications are on. Claude can ask for photos now.", tag: "test" });
    return json({ sent });
  }

  // The page's mic button: audio clip in, text out (Workers AI Whisper).
  if (path === "api/transcribe" && method === "POST") {
    if (!env.AI) return json({ error: "transcription not configured" }, 501);
    if (await limited(env.AI_LIMIT, t)) return json({ error: "too many clips, wait a minute" }, 429);
    const buf = new Uint8Array(await request.arrayBuffer());
    if (!buf.length) return json({ error: "no audio" }, 400);
    if (buf.length > MAX_AUDIO) return json({ error: "clip too long" }, 413);
    const r = await env.AI.run(WHISPER, { audio: base64(buf), language: "en" });
    const out = { text: (r.text || "").trim() };
    if (new URL(request.url).searchParams.get("segments")) {
      out.segments = (r.segments || []).map((s) => ({ start: s.start, end: s.end, text: (s.text || "").trim() }));
    }
    return json(out);
  }

  if (path === "api/snaps" && method === "POST") {
    const form = await request.formData();
    const file = form.get("file");
    if (!file || typeof file === "string" || !file.size) return json({ error: "no file" }, 400);
    if (file.size > MAX_BYTES) return json({ error: "file too large" }, 413);
    const now = Date.now();
    const id = newId(now);
    const req = await env.SNAPS.get(`user/${t}/request.json`).then((o) => o && o.json());
    const meta = {
      id,
      created_ts: now / 1000,
      updated_ts: now / 1000,
      filename: file.name || "photo.jpg",
      note: (form.get("note") || "").trim(),
      pending: form.get("pending") !== "false",
      batch: form.get("batch") || null,
      request: req && form.get("request_id") === req.id ? req.text : null,
    };
    await env.SNAPS.put(`snaps/${t}/${id}.jpg`, file.stream(), {
      httpMetadata: { contentType: file.type || "image/jpeg" },
    });
    await env.SNAPS.put(`meta/${t}/${id}.json`, JSON.stringify(meta));
    return json(meta);
  }

  // Videos: too big for one request, so the phone sends them in parts (R2 multipart).
  if (path === "api/uploads" && method === "POST") {
    const body = await request.json();
    const size = Number(body.size) || 0;
    if (size <= 0) return json({ error: "no size" }, 400);
    if (size > MAX_VIDEO) return json({ error: "video too large (keep it under ~3 minutes)" }, 413);
    const type = String(body.type || "").startsWith("video/") ? String(body.type) : "video/quicktime";
    const filename = String(body.filename || "video.mov").slice(0, 200);
    const ukey = [...crypto.getRandomValues(new Uint8Array(8))].map((b) => b.toString(16).padStart(2, "0")).join("");
    const key = `snaps/${t}/v-${ukey}${videoExt(filename, type)}`;
    const mp = await env.SNAPS.createMultipartUpload(key, { httpMetadata: { contentType: type } });
    const rec = { key, upload_id: mp.uploadId, filename, type, size, batch: body.batch || null,
                  request_id: body.request_id || null, created_ts: Date.now() / 1000 };
    await env.SNAPS.put(`user/${t}/uploads/${ukey}.json`, JSON.stringify(rec));
    return json({ upload: ukey, part_size: PART_SIZE });
  }
  let u = path.match(/^api\/uploads\/([0-9a-f]{16})(?:\/(parts\/(\d{1,3})|poster|complete))?$/);
  if (u) {
    const recObj = await env.SNAPS.get(`user/${t}/uploads/${u[1]}.json`);
    if (!recObj) return json({ error: "no such upload" }, 404);
    const rec = await recObj.json();
    const mp = env.SNAPS.resumeMultipartUpload(rec.key, rec.upload_id);
    if (u[3] && method === "PUT") {
      const n = Number(u[3]);
      if (n < 1 || n > 1000) return json({ error: "bad part" }, 400);
      if (Number(request.headers.get("Content-Length") || 0) > MAX_PART) return json({ error: "part too large" }, 413);
      const buf = await request.arrayBuffer();
      if (!buf.byteLength || buf.byteLength > MAX_PART) return json({ error: "bad part size" }, 400);
      const part = await mp.uploadPart(n, buf);
      return json({ part_number: part.partNumber, etag: part.etag });
    }
    if (u[2] === "poster" && method === "PUT") {
      const buf = await request.arrayBuffer();
      if (!buf.byteLength || buf.byteLength > 2 * 1024 * 1024) return json({ error: "bad poster" }, 400);
      await env.SNAPS.put(rec.key.replace(/\.[a-z0-9]+$/, ".poster.jpg"), buf, { httpMetadata: { contentType: "image/jpeg" } });
      return json({ ok: true });
    }
    if (u[2] === "complete" && method === "POST") {
      const body = await request.json();
      const parts = (body.parts || []).map((p) => ({ partNumber: Number(p.part_number), etag: String(p.etag) }));
      if (!parts.length) return json({ error: "no parts" }, 400);
      const obj = await mp.complete(parts.sort((a, b) => a.partNumber - b.partNumber));
      if (obj.size > MAX_VIDEO) {
        await env.SNAPS.delete(rec.key);
        return json({ error: "video too large" }, 413);
      }
      const now = Date.now();
      const id = newId(now);
      const req = await env.SNAPS.get(`user/${t}/request.json`).then((o) => o && o.json());
      const meta = {
        id, kind: "video", key: rec.key,
        created_ts: rec.created_ts, updated_ts: now / 1000,
        filename: rec.filename, content_type: rec.type, size: obj.size,
        note: String(body.note || "").trim(),
        pending: body.pending !== false,
        batch: rec.batch,
        request: req && rec.request_id === req.id ? req.text : null,
      };
      await env.SNAPS.put(`meta/${t}/${id}.json`, JSON.stringify(meta));
      await env.SNAPS.delete(`user/${t}/uploads/${u[1]}.json`);
      return json(meta);
    }
    if (!u[2] && method === "DELETE") {
      try { await mp.abort(); } catch {}
      await env.SNAPS.delete([`user/${t}/uploads/${u[1]}.json`, rec.key.replace(/\.[a-z0-9]+$/, ".poster.jpg")]);
      return json({ ok: true });
    }
    return json({ error: "not found" }, 404);
  }

  let m = path.match(/^api\/snaps\/([^/]+)$/);
  if (m && method === "GET") {
    const meta = validId(m[1]) ? await readMeta(env, t, m[1]) : null;
    return meta ? json(meta) : json({ error: "no such snap" }, 404);
  }
  if (m && method === "PATCH") {
    if (!validId(m[1])) return json({ error: "no such snap" }, 404);
    const meta = await readMeta(env, t, m[1]);
    if (!meta) return json({ error: "no such snap" }, 404);
    const body = await request.json();
    if (typeof body.note === "string") meta.note = body.note.trim();
    if (typeof body.pending === "boolean") meta.pending = body.pending;
    meta.updated_ts = Date.now() / 1000;
    await env.SNAPS.put(`meta/${t}/${meta.id}.json`, JSON.stringify(meta));
    return json(meta);
  }

  if (path === "api/snaps" && method === "GET") {
    const url = new URL(request.url);
    const since = url.searchParams.get("since");
    const limit = Math.min(Number(url.searchParams.get("limit")) || 30, 200);
    if (since && !validId(since)) return json({ error: "bad since" }, 400);
    const metas = await listMetas(env, t, { since, limit });
    // The phone page wants newest first; the Mac passes since and wants oldest first.
    return json(since ? metas : metas.reverse());
  }

  m = path.match(/^snaps\/([^/]+)\/(thumb\.jpg|image\.jpg|video)$/);
  if (m && method === "GET") {
    if (!validId(m[1])) return new Response("not found", { status: 404 });
    let obj = m[2] === "video" ? null : await env.SNAPS.get(`snaps/${t}/${m[1]}.jpg`);
    if (!obj) { // a video: the file itself, or the poster the phone made for it
      const meta = await readMeta(env, t, m[1]);
      if (!meta?.key) return new Response("not found", { status: 404 });
      obj = await env.SNAPS.get(m[2] === "video" ? meta.key : meta.key.replace(/\.[a-z0-9]+$/, ".poster.jpg"));
    }
    if (!obj) return new Response("not found", { status: 404 });
    return new Response(obj.body, {
      headers: {
        "Content-Type": obj.httpMetadata?.contentType || "image/jpeg",
        "Cache-Control": "private, max-age=86400",
      },
    });
  }

  if (path === "api/request") {
    if (method === "GET") {
      const obj = await env.SNAPS.get(`user/${t}/request.json`);
      return json(obj ? await obj.json() : {});
    }
    if (method === "PUT") {
      const body = await request.json();
      const req = { id: String(body.id || crypto.randomUUID().slice(0, 8)), text: String(body.text || "").trim(),
                    created: new Date().toISOString() };
      await env.SNAPS.put(`user/${t}/request.json`, JSON.stringify(req));
      const pushed = body.push === false ? 0
        : await pushAll(env, t, { title: "Claude wants a photo", body: req.text, tag: "request", url: "./" });
      return json({ ...req, pushed });
    }
    if (method === "DELETE") {
      const url = new URL(request.url);
      const want = url.searchParams.get("id");
      const obj = await env.SNAPS.get(`user/${t}/request.json`);
      const cur = obj ? await obj.json() : null;
      if (cur && (!want || cur.id === want)) await env.SNAPS.delete(`user/${t}/request.json`);
      return json({ ok: true });
    }
  }

  return json({ error: "not found" }, 404);
}

function newToken() {
  return btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(24))))
    .replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // Sign-up: a new private token (hosted relay only).
    if (url.pathname === "/api/new") {
      if (env.OPEN_SIGNUP !== "1") return json({ error: "sign-up is closed on this relay" }, 403);
      if (request.method !== "POST") return json({ error: "POST" }, 405);
      const ip = request.headers.get("CF-Connecting-IP") || "?";
      if (await limited(env.SIGNUP_LIMIT, ip)) return json({ error: "too many sign-ups, try again in a minute" }, 429);
      const token = newToken();
      const tid = await tidOf(token);
      await env.SNAPS.put(`user/${tid}/account.json`, JSON.stringify({ created: new Date().toISOString() }));
      known.add(tid);
      return json({ token, url: `${url.origin}/t/${token}/` });
    }

    const m = url.pathname.match(/^\/t\/([^/]+)(\/.*)?$/);
    const t = m ? await validTenant(env, m[1]) : null;
    if (!t) return new Response("not found", { status: 404 });
    // Relative links in the page need the trailing slash.
    if (!m[2]) return Response.redirect(`${url.origin}/t/${m[1]}/`, 302);
    const path = m[2].slice(1);

    if (path === "" && request.method === "GET") {
      return new Response(PAGE, {
        headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store",
                   "Referrer-Policy": "no-referrer" },
      });
    }
    if (path === "manifest.webmanifest") {
      return new Response(MANIFEST, { headers: { "Content-Type": "application/manifest+json", "Cache-Control": "no-store" } });
    }
    if (path === "sw.js") {
      return new Response(SW, { headers: { "Content-Type": "text/javascript", "Cache-Control": "no-store" } });
    }
    if (path === "static/icon-tape.png" || path === "static/icon.png") {
      return new Response(ICON, { headers: { "Content-Type": "image/png", "Cache-Control": "max-age=86400" } });
    }
    try {
      return await handleApi(request, env, path, t);
    } catch (e) {
      return json({ error: String(e) }, 500);
    }
  },
};
