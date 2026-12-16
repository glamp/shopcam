---
name: lastphoto
description: Look at the most recent photo(s) the user took with shopcam on their phone, with their dictated notes. Use when the user says they sent, took or snapped photos/pics, or says "look at the last photo" / "last 3 photos".
user-invocable: true
argument-hint: "[N, default 1]"
---

# /shopcam:lastphoto [N]

- No argument: call the shopcam MCP tool `get_snap` with id "latest". It returns the
  photo and note, plus every photo sent in the same batch.
- A number N (or "last few", "last 3"): call `get_recent` with n=N (max 12).
- Start your reply with one line listing what you got (count, times, notes) so
  the user can tell they're the right ones. If they doubt it, call
  `show_snaps` to open the same photos in Preview on their Mac.
- Notes come from iOS dictation, so expect speech-to-text slips.
- A video comes back as timestamped keyframes plus a transcript (speech-to-text,
  so expect slips there too). Read them together: what was said at [00:12] goes
  with the frame near t=12s. For a moment between keyframes, call
  `get_video_frame(id, t_s)`.
- Need detail (a gap, a thread, a label, a layer line)? Call `get_image_crop`
  on that region instead of guessing from the downscaled image.
- Relate what you see to the work in this session (the part, the print, the
  code that made it), and say what you see before proposing changes.
