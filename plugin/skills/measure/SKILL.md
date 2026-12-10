---
name: measure
description: Get real dimensions (mm) of a physical part with the shopcam measuring mat. Use when the user wants to measure a part, or when you need exact sizes (lengths, hole diameters, outlines) to model something in build123d/OpenSCAD.
---

# /shopcam:measure

Get measurements from a photo of the part on the printed shopcam mat.

1. Decide what you need, as short snake_case names, e.g. `foot_length`,
   `foot_width`, `pin_hole`, `outline`. Use $ARGUMENTS if given.
2. If the latest snap already shows the mat (get_snap/list_snaps say
   "on the measuring mat: yes") and it's the right part, call
   `request_measurements(id="latest", items=[...])`. Otherwise call
   `request_measurements(id="new", items=[...])`: it pings the phone for a
   photo of the part on the mat first.
3. Tell the user in one line what's happening: phone ping (if new), then the
   measuring page opens on their Mac with your list; click edges, holes and
   outlines, then Send.
4. Use the values. For profiles, `get_outline(id, name)` gives a polygon in
   mm (y up, origin bottom-left) for build123d `Polyline`/`make_face` or
   OpenSCAD `polygon()`.

Notes: values are on the mat plane unless the user set a height for the
measurement (edges raised off the paper). If no mat was printed yet, it's at
https://shopcam.dev (Print the mat), or `shopcam mat`.
