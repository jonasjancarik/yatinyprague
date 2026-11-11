"""Landmarks from OpenStreetMap that the painting model may get wrong, and where they are in a frame.

The model paints what the 3D render looks like, and a fountain's thin stone spire or a statue in a
park looks like a tree to it. A few words in the frame's prompt fix that ("Landmarks, not trees or other objects: a
small slender stone monument, a little left of the centre"), but only for a landmark that can really
be seen in the render: hint at one hidden behind a building and the model invents a large statue on
a roof. So nothing here goes in a prompt by itself. `admin.py hint FRAME` lists the landmarks this
finds in a frame, marks them on its render for a person to check, and sets the hint they choose.

Landmarks come from the same OpenStreetMap extract as builtup.py: statues, sculptures, monuments,
columns, obelisks and named fountains, with a name or a Wikidata entry so tiny or unknown ones are
left out. They are boiled down to data/osm/landmarks.json. Ground heights come from the EU-DEM
(api.opentopodata.org, 25 m grid), fetched for the landmarks a frame needs and kept in
data/osm/landmark_heights.json. Data © OpenStreetMap contributors (ODbL); EU-DEM © Copernicus.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import requests
from pyproj import Transformer

from builtup import OSM, _download, EXTRACT_URL
from camera import Camera, frame_id, parse_frame_id

CACHE = OSM / "landmarks.json"
HEIGHTS = OSM / "landmark_heights.json"
HEIGHT_API = "https://api.opentopodata.org/v1/eudem25m"
EDGE = 0.06  # a landmark this close to a frame's edge (share of its width) is cut off; leave it out

STONE = {"stone", "limestone", "sandstone", "granite", "marble", "concrete"}
METAL = {"bronze": "bronze", "metal": "metal", "copper": "copper", "steel": "metal", "iron": "metal"}


def _kind(t: dict) -> str | None:
    """A plain description of what the landmark is, or None for things too small or flat to matter."""
    hist, mem, art = t.get("historic"), t.get("memorial"), t.get("artwork_type")
    if t.get("amenity") == "fountain":
        return "fountain monument" if art in ("statue", "sculpture") or hist == "monument" else "fountain"
    if mem == "column" or t.get("man_made") == "column":
        return "column with a statue on top"
    if mem == "obelisk" or t.get("man_made") == "obelisk":
        return "obelisk"
    if mem == "statue" or art == "statue":
        return "statue on a pedestal"
    if mem == "sculpture" or art == "sculpture":
        return "sculpture"
    if hist == "monument" or mem == "war_memorial":
        return "monument"
    return None


def describe(t: dict) -> str:
    """Words for the prompt: what it is and what it's made of, never its name (the model would write it)."""
    kind = _kind(t)
    mat = (t.get("material") or "").lower()
    made = METAL.get(mat) or ("stone" if mat in STONE else "")
    if not made:
        made = "bronze" if kind == "statue on a pedestal" else "stone"
    style = "neo-Gothic " if "gothic" in (t.get("building:architecture") or "").lower() else ""
    return f"a small {style}{made} {kind}"


def landmarks() -> list[dict]:
    """Every landmark in the extract: OSM id, name, S-JTSK x and y, and its description."""
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    import osmium
    pbf = OSM / "Prag.osm.pbf"
    if not pbf.exists():
        _download(EXTRACT_URL, pbf)
    to_krovak = Transformer.from_crs(4326, 5514, always_xy=True)
    found = []

    def keep(osm_id: str, t: dict, lon: float, lat: float):
        if _kind(t) and ("wikidata" in t or "name" in t):
            x, y = to_krovak.transform(lon, lat)
            found.append(dict(id=osm_id, name=t.get("name") or t.get("description") or "", lon=round(lon, 6),
                              lat=round(lat, 6), x=round(x, 1), y=round(y, 1), desc=describe(t)))

    class Handler(osmium.SimpleHandler):
        def node(self, n):
            if n.tags:
                keep(f"n{n.id}", dict(n.tags), n.location.lon, n.location.lat)

        def area(self, a):  # closed ways and multipolygon relations, at the middle of their outline
            t = dict(a.tags)
            if not _kind(t):
                return
            pts = [(n.lon, n.lat) for ring in a.outer_rings() for n in ring]
            if pts:
                keep(("w" if a.from_way() else "r") + str(a.orig_id()), t,
                     sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    Handler().apply_file(str(pbf), locations=True)
    # the same landmark is often mapped twice (a point and an outline): keep the better described one
    found.sort(key=lambda m: -len(m["desc"]))
    kept: list[dict] = []
    for m in found:
        if all(math.hypot(m["x"] - k["x"], m["y"] - k["y"]) > 8 for k in kept):
            kept.append(m)
    found = kept
    CACHE.write_text(json.dumps(found, ensure_ascii=False, indent=0))
    return found


def heights(marks: list[dict]) -> dict[str, float]:
    """Ground height (m) under each landmark, from the EU-DEM; fetched once and kept."""
    known = json.loads(HEIGHTS.read_text()) if HEIGHTS.exists() else {}
    todo = [m for m in marks if m["id"] not in known]
    for k in range(0, len(todo), 100):  # the public API takes 100 places a request, one request a second
        batch = todo[k:k + 100]
        r = requests.get(HEIGHT_API, params={"locations": "|".join(f"{m['lat']},{m['lon']}" for m in batch)},
                         timeout=60, headers={"User-Agent": "yatinyprague-planner"})
        r.raise_for_status()
        for m, res in zip(batch, r.json()["results"]):
            if res["elevation"] is not None:
                known[m["id"]] = round(res["elevation"], 1)
        HEIGHTS.write_text(json.dumps(known))
        time.sleep(1.1)
    return known


def where(px: float, py: float) -> str:
    """Words for a place in the picture (0-1 from the left and from the top), as the model understands them."""
    def band(v: float, words: tuple[str, str, str, str]) -> str | None:
        return words[0] if v < 0.3 else words[1] if v < 0.43 else None if v <= 0.57 else words[2] if v <= 0.7 else words[3]

    col = band(px, ("left", "a little left of the centre", "a little right of the centre", "right"))
    row = band(py, ("top", "a little above the centre", "a little below the centre", "bottom"))
    if row in ("top", "bottom") and col in ("left", "right"):
        return f"{row} {col}"
    return ", ".join(w for w in (row, col) if w) or "in the centre"


def in_frame(frame_id: str) -> list[dict]:
    """The landmarks inside a frame, nearest the middle first, each with its place in the picture:
    px, py (0-1 from the left and top) and the words for it."""
    view, i, j = parse_frame_id(frame_id)
    cam = Camera.load(view)
    marks = landmarks()
    u0, v0, u1, v1 = cam.frame_rect(i, j)
    # a first cut with the highest and lowest ground, before fetching heights for what's left
    xy = np.array([[m["x"], m["y"]] for m in marks])
    near = []
    for z in cam.z_range:
        uv = cam.to_screen(np.column_stack([xy, np.full(len(xy), z)]))
        near.append((uv[:, 0] > u0) & (uv[:, 0] < u1) & (uv[:, 1] > v0 - 400) & (uv[:, 1] < v1 + 400))
    cand = [m for m, ok in zip(marks, near[0] | near[1]) if ok]
    zs = heights(cand)
    out = []
    for m in cand:
        if m["id"] not in zs:
            continue
        u, v = cam.to_screen([[m["x"], m["y"], zs[m["id"]]]])[0]
        px, py = (u - u0) / (u1 - u0), (v1 - v) / (v1 - v0)
        if EDGE < px < 1 - EDGE and EDGE < py < 1 - EDGE:
            out.append(dict(m, z=zs[m["id"]], px=round(px, 3), py=round(py, 3), place=where(px, py)))
    return sorted(out, key=lambda m: math.hypot(m["px"] - 0.5, m["py"] - 0.5))


def every_frame(frames: list[dict]) -> list[dict]:
    """The landmarks of every planned frame (plan/frames.json rows), for the map's report form: one row per
    landmark and frame, with its place in that frame."""
    marks = landmarks()
    zs = heights(marks)
    marks = [m for m in marks if m["id"] in zs]
    xyz = np.array([[m["x"], m["y"], zs[m["id"]]] for m in marks])
    planned: dict[str, set[tuple[int, int]]] = {}
    for f in frames:
        planned.setdefault(f["view"], set()).add((f["i"], f["j"]))
    rows = []
    for view, have in planned.items():
        cam = Camera.load(view)
        uv = cam.to_screen(xyz)
        half, step = cam.frame_m / 2, cam.step_m
        for m, (u, v) in zip(marks, uv):
            # frame (i, j) spans u in i*step ± half and v in -j*step ± half
            for i in range(math.ceil((u - half) / step), math.floor((u + half) / step) + 1):
                for j in range(math.ceil((-v - half) / step), math.floor((-v + half) / step) + 1):
                    if (i, j) not in have:
                        continue
                    px, py = (u - (i * step - half)) / (2 * half), ((-j * step + half) - v) / (2 * half)
                    if EDGE < px < 1 - EDGE and EDGE < py < 1 - EDGE:
                        rows.append(dict(frame_id=frame_id(view, i, j), osm_id=m["id"], name=m["name"][:120],
                                         descr=m["desc"], px=round(px, 3), py=round(py, 3), place=where(px, py)))
    return rows


def hint_text(marks: list[dict]) -> str:
    """The words added to a frame's prompt for the landmarks a person picked."""
    return "Landmarks, not trees or other objects: " + "; ".join(f"{m['desc']}, {m['place']}" for m in marks) + "."


if __name__ == "__main__":
    import sys
    for fid in sys.argv[1:]:
        for m in in_frame(fid):
            print(fid, m["id"], m["name"][:40], m["desc"], "|", m["place"], m["px"], m["py"])
