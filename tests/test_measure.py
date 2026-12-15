import asyncio
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402

from shopcam import mat, mcp_server  # noqa: E402
from shopcam.server import create_app  # noqa: E402
from shopcam.store import Store  # noqa: E402


@pytest.fixture(scope="module")
def photo_jpg():
    ok, buf = cv2.imencode(".jpg", synth.photo(), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = Store(tmp_path)
    monkeypatch.setattr(mcp_server, "_store", s)
    return s


def test_mat_geometry_and_pdf(tmp_path):
    c = mat.marker_corners()
    assert len(c) == 38 and len({tuple(v[0]) for v in c.values()}) == 38
    for paper in mat.PAPERS:
        p = mat.save_pdf(tmp_path / f"{paper}.pdf", paper, dpi=300)
        assert p.read_bytes().startswith(b"%PDF")


def test_mat_v2_clears_printer_margins():
    # Printers commonly leave ~12.7 mm unprinted at the top and bottom; v1's rows
    # sat 10.7 mm in and came out clipped.
    w, h = mat.LAYOUTS[2].frame
    for pw, ph in mat.PAPERS.values():
        assert min(pw - w, ph - h) / 2 >= 17
    assert not set(mat.LAYOUTS[1].ids) & set(mat.LAYOUTS[2].ids)
    assert not (set(mat.LAYOUTS[1].ids) | set(mat.LAYOUTS[2].ids)) & set(mat.LAYOUTS[3].ids)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_either_mat_is_recognised(version):
    lay = mat.LAYOUTS[version]
    page = np.array(mat.render("letter", 150, lay).convert("L"))
    page = cv2.copyMakeBorder(page, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    cal = mat.calibrate(page)
    assert cal.layout == lay and cal.markers == 38 and cal.rms_mm < 0.1
    assert cal.to_json()["mat"] == version
    assert mat.layout_of(cal.to_json()) == lay
    assert mat.layout_of({"version": 1}) == mat.LAYOUTS[1]  # calib.json from before v2


def test_mat_photo_is_calibrated_on_upload(store, photo_jpg):
    meta = store.add(photo_jpg, "mat.jpg", pending=False)
    assert meta["mat"]["markers"] >= 30 and meta["mat"]["rms_mm"] < 0.1
    flat = cv2.imread(str(store.flat_path(meta["id"])))
    assert flat.shape[:2] == (round(mat.FRAME_H * 20), round(mat.FRAME_W * 20))


def test_plain_photo_is_not_calibrated(store):
    img = np.full((600, 800, 3), 200, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    meta = store.add(buf.tobytes(), "x.jpg")
    assert meta["mat"] is None and store.calib(meta["id"]) is None


def test_measure_api_and_values(store, photo_jpg):
    meta = store.add(photo_jpg, "mat.jpg", pending=False)
    sid = meta["id"]
    c = TestClient(create_app(store))
    x, y, w, h = synth.PLATE
    cx, cy, r = synth.HOLE
    # sloppy clicks, ~1 mm off the edges
    d = c.post(f"/api/snaps/{sid}/fit", json={"kind": "distance", "points": [[x + .8, y + 5], [x + w - 1.1, y + 5]]}).json()
    circ = c.post(f"/api/snaps/{sid}/fit", json={"kind": "circle", "points": [[cx + .6, cy - .5], [cx + r + 1, cy]]}).json()
    out = c.post(f"/api/snaps/{sid}/fit", json={"kind": "outline", "points": [[x + 4, y + 4]]}).json()
    items = [{"id": "1", "name": "plate_width", "height": 0, **d},
             {"id": "2", "name": "hole", "height": 0, **circ},
             {"id": "3", "name": "plate", "height": 0, **out}]
    saved = c.put(f"/api/snaps/{sid}/measurements", json={"todo": [{"name": "plate_width"}], "items": items, "done": True}).json()
    v = {m["name"]: m["value"] for m in saved["items"]}
    assert abs(v["plate_width"]["mm"] - w) < 0.1
    assert abs(v["hole"]["diameter_mm"] - 2 * r) < 0.1
    assert abs(v["plate"]["min_rect_mm"][0] - w) < 0.15 and abs(v["plate"]["min_rect_mm"][1] - h) < 0.15
    assert v["plate"]["holes"] == 1

    # height above the mat shrinks it toward the camera
    items[0]["height"] = 10
    lifted = c.put(f"/api/snaps/{sid}/measurements", json={"items": items}).json()["items"][0]["value"]["mm"]
    D = store.calib(sid)["camera"]["height_mm"]
    assert lifted == pytest.approx(v["plate_width"]["mm"] * (D - 10) / D, rel=1e-3)

    st = c.get(f"/api/snaps/{sid}/measure").json()
    assert st["calib"]["markers"] >= 30 and "H" not in st["calib"]
    assert c.get("/measure/" + sid).status_code == 200
    assert c.get(f"/snaps/{sid}/flat.jpg").status_code == 200


def test_mcp_request_measurements_waits_for_send(store, photo_jpg, monkeypatch):
    meta = store.add(photo_jpg, "mat.jpg", pending=False)
    sid = meta["id"]
    opened = []
    monkeypatch.setattr(mcp_server, "ui_base", lambda: "http://127.0.0.1:9")
    monkeypatch.setattr(mcp_server.subprocess, "run", lambda args, **k: opened.append(args))

    async def user():
        for _ in range(100):
            await asyncio.sleep(0.2)
            ms = store.measurements(sid)
            if ms["todo"]:
                break
        assert [t["name"] for t in ms["todo"]] == ["plate_width", "hole_dia"]
        assert {m["name"] for m in ms["items"]} == {"part", "part_hole_1"}  # measured before the page opens
        x, y, w, h = synth.PLATE
        g = cv2.imread(str(store.flat_path(sid)), cv2.IMREAD_GRAYSCALE)
        from shopcam import measure
        d = measure.distance(g, (x + .5, y + 9), (x + w - .5, y + 9))
        store.save_measurements(sid, {**ms, "items": ms["items"] + [{"id": "a", "name": "plate_width", **d}], "done": True})

    async def run():
        t = asyncio.create_task(user())
        out = await mcp_server.request_measurements("latest", ["plate_width", "hole_dia"], timeout_s=20)
        await t
        return out

    text = asyncio.run(run())[0]
    assert "plate_width: 60.0" in text and "not measured: hole_dia" in text
    assert "part: outline 60.0" in text and "part_hole_1: ⌀ 12.0" in text
    assert opened and opened[0][-1].endswith(f"/measure/{sid}")
    assert "measurable with request_measurements" in mcp_server._describe(store.get(sid))


def test_mcp_refuses_non_mat_photo(store):
    img = np.full((600, 800, 3), 200, np.uint8)
    store.add(cv2.imencode(".jpg", img)[1].tobytes(), "x.jpg", pending=False)
    out = asyncio.run(mcp_server.request_measurements("latest", ["a"], timeout_s=5))
    assert "doesn't show the measuring mat" in out[0]


def test_get_outline_is_cad_ready(store, photo_jpg):
    meta = store.add(photo_jpg, "mat.jpg", pending=False)
    g = cv2.imread(str(store.flat_path(meta["id"])), cv2.IMREAD_GRAYSCALE)
    from shopcam import measure
    x, y, w, h = synth.PLATE
    o = measure.outline(g, (x + 3, y + 3))
    store.save_measurements(meta["id"], {"items": [{"id": "o", "name": "plate", "height": 0, **o}], "done": True})
    j = json.loads(mcp_server.get_outline(meta["id"], "plate"))
    pts = np.array(j["outer"])
    assert pts.min(0) == pytest.approx([0, 0], abs=1e-6)
    assert j["size"] == pytest.approx([w, h], abs=0.15) and len(j["holes"]) == 1


def test_auto_measures_the_part_without_clicks(store, photo_jpg):
    from shopcam import measure
    meta = store.add(photo_jpg, "mat.jpg", pending=False)
    items = measure.auto(cv2.imread(str(store.flat_path(meta["id"]))))
    by = {m["name"]: m for m in items}
    assert set(by) == {"part", "part_hole_1"}  # the mat's own printing is not a part
    x, y, w, h = synth.PLATE
    cx, cy, r = synth.HOLE
    part = by["part"]
    assert part["min_rect"]["w"] == pytest.approx(w, abs=0.15) and part["min_rect"]["h"] == pytest.approx(h, abs=0.15)
    assert part["corner_radius"] < 0.5 and part["wall_mm"] == 0
    hole = by["part_hole_1"]
    assert hole["diameter"] == pytest.approx(2 * r, abs=0.1)
    assert hole["center"] == pytest.approx([cx, cy], abs=0.1)


def test_empty_mat_finds_nothing(store, monkeypatch):
    from shopcam import measure
    monkeypatch.setattr(synth, "PLATE", (0, 0, 0, 0))  # a dot outside the white field
    monkeypatch.setattr(synth, "HOLE", (0, 0, 0))
    img = synth.photo()
    meta = store.add(cv2.imencode(".jpg", img)[1].tobytes(), "mat.jpg", pending=False)
    assert measure.auto(cv2.imread(str(store.flat_path(meta["id"])))) == []


def test_page_load_fills_in_auto_measurements_once(store, photo_jpg):
    meta = store.add(photo_jpg, "mat.jpg", pending=False)
    c = TestClient(create_app(store))
    st = c.get(f"/api/snaps/{meta['id']}/measure").json()["measurements"]
    assert st["auto"] and [m["name"] for m in st["items"]] == ["part", "part_hole_1"]
    assert st["items"][0]["value"]["min_rect_mm"][0] == pytest.approx(60, abs=0.15)
    # the user deletes one; reloading doesn't bring it back
    c.put(f"/api/snaps/{meta['id']}/measurements", json={"items": st["items"][:1]})
    again = c.get(f"/api/snaps/{meta['id']}/measure").json()["measurements"]
    assert [m["name"] for m in again["items"]] == ["part"]


def test_hand_edits_notes_and_redetect(store, photo_jpg):
    meta = store.add(photo_jpg, "mat.jpg", pending=False)
    sid = meta["id"]
    c = TestClient(create_app(store))
    items = c.get(f"/api/snaps/{sid}/measure").json()["measurements"]["items"]
    part = next(m for m in items if m["name"] == "part")
    # drag a corner out 5 mm: the size comes from the points now, not the stale fit
    x, y, w, h = synth.PLATE
    k = max(range(len(part["points"])), key=lambda i: part["points"][i][0] + part["points"][i][1])
    part["points"][k] = [part["points"][k][0] + 5, part["points"][k][1]]
    part.pop("min_rect"), part.pop("corner_radius", None)
    part.update(edited=True, note="the bottom face")
    pin = {"id": "n1", "name": "note_1", "kind": "note", "point": [70, 90], "note": "mates with the bracket"}
    saved = c.put(f"/api/snaps/{sid}/measurements",
                  json={"items": [part, pin], "note": "PLA, printed flat", "done": True}).json()
    assert saved["note"] == "PLA, printed flat"
    assert saved["items"][0]["value"]["min_rect_mm"][0] > w + 1
    text = mcp_server._summary(sid)
    assert "(adjusted by hand)" in text and "note: the bottom face" in text
    assert "note pinned at (70.0, 90.0): mates with the bracket" in text
    assert "note from the user: PLA, printed flat" in text
    # re-detect finds the original again, without saving
    found = c.post(f"/api/snaps/{sid}/auto").json()["items"]
    assert [m["name"] for m in found] == ["part", "part_hole_1"]
    assert found[0]["value"]["min_rect_mm"][0] == pytest.approx(w, abs=0.15)
    assert len(store.measurements(sid)["items"]) == 2


# ---- close-ups: the v3 dot grid ---------------------------------------------------

CLOSEUPS = [dict(), dict(rot=-25, tilt=(-0.06, 0.05), width_mm=35, seed=1), dict(rot=95, width_mm=60, seed=2),
            dict(rot=40, width_mm=28, tilt=(0.08, 0.02), seed=4), dict(rot=-60, width_mm=30, tilt=(-0.08, -0.06), seed=6)]


def test_v3_mat_has_a_dot_grid_clear_of_its_printing():
    pts = mat.dot_centres()
    assert len(pts) > 500 and not len(mat.dot_centres(mat.LAYOUTS[2]))
    fx0, fy0, fx1, fy1 = mat.FIELD
    assert pts[:, 0].min() > fx0 and pts[:, 0].max() < fx1 and pts[:, 1].min() > fy0 + 20
    assert pts[:, 1].max() < mat.BAR[1] - 5


@pytest.mark.parametrize("kw", CLOSEUPS)
def test_closeup_without_markers_is_measured_from_the_dots(kw):
    from shopcam import measure
    img = synth.closeup(**kw)
    cal = mat.calibrate(img)
    assert cal is not None and cal.mode == "dots" and cal.markers == 0
    assert cal.dots >= mat.MIN_DOTS and cal.rms_mm < 0.05
    cj = cal.to_json()
    assert cj["mode"] == "dots" and cj["field_mm"][:2] == [0, 0]
    items = {m["name"]: m for m in measure.auto(mat.flatten(img, cal), calib=cj)}
    assert set(items) == {"part", "part_hole_1"}  # the dots are not parts
    x, y, w, h = synth.SMALL  # drawn a 600 dpi pixel (0.04 mm) bigger: PIL's rectangles include both ends
    assert items["part"]["min_rect"]["w"] == pytest.approx(w, abs=0.08)
    assert items["part"]["min_rect"]["h"] == pytest.approx(h, abs=0.08)
    assert items["part"]["wall_mm"] == 0  # the hole near the edge isn't a side wall
    assert items["part_hole_1"]["diameter"] == pytest.approx(2 * synth.SMALL_HOLE[2], abs=0.05)


def test_closeup_upload_measures_through_the_api(store):
    ok, buf = cv2.imencode(".jpg", synth.closeup(), [cv2.IMWRITE_JPEG_QUALITY, 90])
    meta = store.add(buf.tobytes(), "close.jpg", pending=False)
    assert meta["mat"]["mode"] == "dots" and meta["mat"]["dots"] >= mat.MIN_DOTS
    c = TestClient(create_app(store))
    st = c.get(f"/api/snaps/{meta['id']}/measure").json()
    assert st["calib"]["mode"] == "dots"
    v = {m["name"]: m["value"] for m in st["measurements"]["items"]}
    assert v["part"]["min_rect_mm"][0] == pytest.approx(synth.SMALL[2], abs=0.1)
    assert v["part_hole_1"]["diameter_mm"] == pytest.approx(2 * synth.SMALL_HOLE[2], abs=0.1)
    # clicking an outline works on the close-up too, without the dots getting in
    x, y = np.array(v["part_hole_1"]["center_mm"]) + [5, 0]
    out = c.post(f"/api/snaps/{meta['id']}/fit", json={"kind": "outline", "points": [[x, y]]}).json()
    assert out["min_rect"]["w"] == pytest.approx(synth.SMALL[2], abs=0.15)
    assert "close-up" in mcp_server._summary(meta["id"])


def test_closeup_away_from_any_part_finds_nothing():
    from shopcam import measure
    img = synth.closeup(center=(80.0, 60.0), rot=180, width_mm=40, seed=3)
    cal = mat.calibrate(img)
    assert cal.mode == "dots"
    assert measure.auto(mat.flatten(img, cal), calib=cal.to_json()) == []


def test_dots_are_not_imagined():
    rng = np.random.default_rng(0)
    assert mat.calibrate((rng.random((2000, 1500)) * 255).astype(np.uint8)) is None
    spots = np.full((2000, 1500), 230, np.uint8)
    for _ in range(300):
        cv2.circle(spots, (int(rng.integers(0, 1500)), int(rng.integers(0, 2000))), int(rng.integers(3, 12)), 40, -1)
    assert mat.calibrate(spots) is None
    # an old mat's close-up has no dots: still not measurable
    page = np.array(mat.render("letter", 600, mat.LAYOUTS[2]).convert("L"))
    assert mat.calibrate(page[2500:4000, 1200:2400]) is None


def test_closeup_on_grainy_paper():
    # Real paper has grain and faint shadows that pass a plain threshold as "dots"
    # and crowd out the grid (seen on the first real close-up).
    img = synth.closeup(seed=7).astype(np.int16)
    rng = np.random.default_rng(7)
    h, w = img.shape[:2]
    for _ in range(250):
        cv2.circle(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(3, 14)),
                   (int(rng.integers(150, 205)),) * 3, -1)
    cal = mat.calibrate(np.clip(img, 0, 255).astype(np.uint8))
    assert cal is not None and cal.mode == "dots" and cal.rms_mm < 0.05


def test_closeup_view_follows_the_photo_on_grey_paper():
    # Real paper photographs grey. The flattened close-up used to keep the dot grid's
    # axes and fill the corners the photo didn't reach with white: that border read
    # as one big part around everything.
    from shopcam import measure
    img = (synth.closeup(rot=30, seed=8).astype(np.float32) * 0.85).astype(np.uint8)
    cal = mat.calibrate(img)
    assert cal.mode == "dots"
    turn = cal.to_json()["lattice_mm"][3]
    assert min(abs((turn - 30) % 90), abs((turn - 30) % 90 - 90)) < 2  # the grid is turned 30 deg in view
    flat = mat.flatten(img, cal)
    assert (flat > 245).mean() < 0.01  # nothing outside the photo
    items = {m["name"]: m for m in measure.auto(flat, calib=cal.to_json())}
    assert items["part"]["min_rect"]["w"] == pytest.approx(synth.SMALL[2], abs=0.08)


@pytest.mark.parametrize("kw", [dict(), dict(rot=-25, tilt=(-0.06, 0.05), width_mm=35, seed=1)])
def test_cast_shadow_is_not_part_of_the_part(kw):
    from shopcam import measure
    img = synth.closeup(shadow=True, **kw)
    cal = mat.calibrate(img)
    items = {m["name"]: m for m in measure.auto(mat.flatten(img, cal), calib=cal.to_json())}
    x, y, w, h = synth.SMALL
    assert items["part"]["min_rect"]["w"] == pytest.approx(w, abs=0.15)
    assert items["part"]["min_rect"]["h"] == pytest.approx(h, abs=0.15)
