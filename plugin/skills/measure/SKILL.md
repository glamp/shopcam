---
name: measure
description: Get real dimensions (mm) of a physical part with the shopcam measuring mat. Use when the user wants to measure a part, or when you need exact sizes (lengths, hole diameters, outlines) to model something in build123d/OpenSCAD.
---

# /shopcam:measure

Measure whatever the user puts on the printed shopcam mat. It's automatic:
every part on the mat gets its outline (top face), size, corner radius and
round holes (diameter + centre). The user only checks the result and sends.

1. Don't ask what to measure, and don't make up a checklist. Only pass
   `items` for a specific feature you need by name that an outline and its
   holes won't give (e.g. `slot_depth`, `boss_dia`), or what $ARGUMENTS names.
2. If the latest snap already shows the mat (get_snap/list_snaps say
   "on the measuring mat: yes"), call `request_measurements(id="latest")`.
   Otherwise `request_measurements(id="new")`: it pings the phone for a photo
   of the part on the mat first. Whatever's on the mat is the part.
3. Tell the user in one line: phone ping (if new), then the page opens on
   their Mac already measured; check the outlines and hit Send.
4. Use the values. For profiles, `get_outline(id, "part")` gives a polygon in
   mm (y up, origin bottom-left) for build123d `Polyline`/`make_face` or
   OpenSCAD `polygon()`. If a part is flagged raised (its side wall shows),
   the outline is its top face and reads slightly big: ask for the thickness
   (calipers) and re-read with that as h, or say the size is the top face's.

Small parts (under ~30 mm): a close-up measures better than the whole mat.
On a v3 mat (dot grid in the white area) the markers needn't be in frame:
ask with `request_photo("close-up of the part, phone flat above, dots all
around it")`, then `request_measurements(id="latest")`. Its coordinates are
local to that photo; raised features need their height set, as the camera
is close. A v1/v2 mat (no dots) needs the markers in frame.

If no mat was printed yet, it's at https://shopcam.dev (Print the mat), or
`shopcam mat`.
