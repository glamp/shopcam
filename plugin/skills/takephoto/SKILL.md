---
name: takephoto
description: Ask the user to take a photo on their phone and wait for it. Sends a push to their phone, then returns the photo and dictated note. Use when the user wants to show you something physical, or when seeing the real part would settle a question.
user-invocable: true
argument-hint: "[what to photograph]"
---

# /shopcam:takephoto

Call the shopcam MCP tool `request_photo` with `what` = a short instruction for
the user's phone.

- If $ARGUMENTS says what to shoot, use it (tidied into one clear line).
- If not, write the request from context: what you need to see and from which
  angle, e.g. "Hinge from the side, both parts in frame". If nothing in the
  session points anywhere, leave `what` empty.
- If motion matters (how a hinge swings, where a latch slips) or an explanation
  would help, ask for a video instead, e.g. "Short video of the latch closing,
  talk through what goes wrong". It comes back as keyframes + transcript.
- Before calling, tell the user in one line that you've pinged their phone.
- The call blocks until they send the photo (default 5 min). If it times out,
  say so and stop; don't call it again unprompted.
- Then look at the photo and note as in /shopcam:lastphoto: crop with
  `get_image_crop` for detail, and connect it to the work in this session.
