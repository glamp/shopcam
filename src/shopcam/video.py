"""Videos from the phone: keyframes + a transcript, so Claude can read them.

Like /recording-to-prompt, but Claude Code itself looks at the frames: we
only pick them. ffmpeg comes from the imageio-ffmpeg wheel (no brew needed).

    keyframes()      a handful of frames where something changes, with times
    extract_audio()  small mono mp3 for Whisper (the relay's api/transcribe)
    frame_at()       one full-resolution frame, for detail between keyframes
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

VIDEO_EXT = {".mov", ".mp4", ".m4v"}
FRAME_PX = 1568  # Claude's vision downsamples past this anyway
SAMPLE_FPS = 2


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg not found (pip install imageio-ffmpeg, or brew install ffmpeg)")
        return exe


def _run(args: list[str], timeout: float = 300) -> subprocess.CompletedProcess:
    return subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", *args],
                          capture_output=True, timeout=timeout)


def is_video(filename: str = "", content_type: str = "") -> bool:
    return (content_type or "").startswith("video/") or Path(filename).suffix.lower() in VIDEO_EXT


def probe(path: Path) -> dict:
    """duration_s, width, height (as displayed, rotation applied), has_audio."""
    err = _run(["-i", str(path)], timeout=60).stderr.decode(errors="replace")
    out = {"duration_s": 0.0, "width": 0, "height": 0, "has_audio": " Audio: " in err}
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if m:
        out["duration_s"] = round(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), 2)
    m = re.search(r"Video: .*?, (\d{2,5})x(\d{2,5})", err)
    if m:
        out["width"], out["height"] = int(m[1]), int(m[2])
    rot = re.search(r"(?:rotate\s*:\s*|rotation of )(-?\d+(?:\.\d+)?)", err)
    if rot and round(abs(float(rot[1]))) % 180 == 90:
        out["width"], out["height"] = out["height"], out["width"]
    if " Video: " not in err or out["duration_s"] <= 0:  # a still image has no duration
        raise ValueError("not a video")
    return out


def _scale(max_px: int) -> str:
    return f"scale='if(gt(iw,ih),min({max_px},iw),-2)':'if(gt(iw,ih),-2,min({max_px},ih))'"


def keyframes(path: Path, out_dir: Path, max_frames: int = 16,
              duration_s: float | None = None) -> list[dict]:
    """Pick up to max_frames frames: first, last, wherever the picture changes,
    and at least one per stretch of the clip. Writes out_dir/NNNN_<t>s.jpg."""
    import cv2
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
        r = _run(["-i", str(path), "-vf", f"fps={SAMPLE_FPS},{_scale(FRAME_PX)}",
                  "-q:v", "3", f"{tmp}/s_%05d.jpg"])
        files = sorted(Path(tmp).glob("s_*.jpg"))
        if not files:
            raise ValueError("couldn't decode the video: " + r.stderr.decode(errors="replace")[-300:])
        # fps filter: sample i (0-based) is at about i / fps
        times = [i / SAMPLE_FPS for i in range(len(files))]
        smalls = []
        for f in files:
            g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            smalls.append(cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32))
        n = len(files)
        change = [0.0] + [float(np.mean(np.abs(smalls[i] - smalls[i - 1]))) for i in range(1, n)]

        k = min(max_frames, n)
        keep = {0, n - 1} if k > 1 else {0}
        # Coverage: one frame per window, the most changed one in it.
        windows = max(1, k // 2)
        for w in range(windows):
            lo, hi = w * n // windows, max(w * n // windows + 1, (w + 1) * n // windows)
            if not any(lo <= i < hi for i in keep):
                keep.add(max(range(lo, hi), key=lambda i: change[i]))
        # The rest: biggest changes, not right next to a frame we already have.
        for i in sorted(range(n), key=lambda i: -change[i]):
            if len(keep) >= k:
                break
            if change[i] > 2.0 and all(abs(i - j) > 1 for j in keep):
                keep.add(i)
        # Still short (a calm clip): fill evenly.
        for i in np.linspace(0, n - 1, k).round().astype(int):
            if len(keep) >= k:
                break
            keep.add(int(i))

        frames = []
        for num, i in enumerate(sorted(keep)[:k], 1):
            t = round(times[i], 1)
            if duration_s:
                t = min(t, duration_s)
            name = f"{num:04d}_{t:.1f}s.jpg"
            shutil.move(str(files[i]), out_dir / name)
            frames.append({"t": t, "file": name})
    return frames


def extract_audio(path: Path) -> bytes | None:
    """Mono 16 kHz mp3 (~4 KB/s), or None if the clip has no sound."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "a.mp3"
        r = _run(["-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(out)])
        if r.returncode or not out.is_file() or out.stat().st_size < 500:
            return None
        return out.read_bytes()


def frame_at(path: Path, t_s: float, max_px: int = FRAME_PX) -> bytes:
    """One JPEG frame at t_s seconds."""
    r = _run(["-ss", f"{max(0.0, t_s):.3f}", "-i", str(path), "-frames:v", "1",
              "-vf", _scale(max_px), "-q:v", "2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"], timeout=60)
    if not r.stdout:
        raise ValueError(f"no frame at {t_s}s")
    return r.stdout


# ---- transcription ---------------------------------------------------------------

WHISPER_MODEL = Path(os.environ.get("WHISPER_MODEL",
                                    "~/.recording-to-prompt/models/ggml-base.bin")).expanduser()


def whisper_cli(audio: bytes) -> dict | None:
    """Offline fallback: whisper.cpp (brew install whisper-cpp) + a ggml model."""
    exe = shutil.which("whisper-cli")
    if not exe or not WHISPER_MODEL.is_file():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        mp3, wav = Path(tmp) / "a.mp3", Path(tmp) / "a.wav"
        mp3.write_bytes(audio)
        _run(["-i", str(mp3), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
        subprocess.run([exe, "-m", str(WHISPER_MODEL), "-l", "auto", "-osrt", "-of",
                        str(Path(tmp) / "w"), str(wav)], capture_output=True, timeout=600)
        srt = Path(tmp) / "w.srt"
        if not srt.is_file():
            return None
        return parse_srt(srt.read_text())


def parse_srt(text: str) -> dict:
    segs = []
    ts = lambda h, m, s, ms: int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000  # noqa: E731
    for block in re.split(r"\n\s*\n", text.strip()):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)\s*\n(.+)", block, re.S)
        if m:
            segs.append({"start": round(ts(*m.groups()[:4]), 2), "end": round(ts(*m.groups()[4:8]), 2),
                         "text": " ".join(m[9].split())})
    return {"text": " ".join(s["text"] for s in segs).strip(), "segments": segs}


def stamp(t: float) -> str:
    t = int(t)
    return f"{t // 60:02d}:{t % 60:02d}"


def transcript_lines(tr: dict) -> str:
    """'[00:03] text' lines, or the plain text if there are no segments."""
    if tr.get("segments"):
        return "\n".join(f"[{stamp(s['start'])}] {s['text'].strip()}" for s in tr["segments"]
                         if s.get("text", "").strip())
    return tr.get("text", "")
