"""One colour for the river: every painting's water evened out before it goes on the map.

Each painting picks its own shade for the Vltava, so on the stitched map the river changes colour
where frames meet, and over wide flat water no seam fade can hide that. Before blending, the map
replaces the slowly varying colour of each painting's water with one colour for its painter (one for
the FastCello LoRA, one for the GPT version, ...). Ripples, waves and other detail finer than about
40 px stay as painted, and so do bridges, boats and the banks.

Where the water is comes from OpenStreetMap's water areas (rivers, lakes, ponds), seen through the
frame's camera. The water surface's height decides where it lands in the picture and the Vltava drops
at its weirs, so each painting is matched against a few heights and keeps the one that lines up with
its painted water best. Of that area, only the pixels close in colour to the painting's own water
count as water. Frames with only a little water (a pond, a fountain) are left as painted.

The colours are set in project.json under "water", keyed by a piece of the painting's pipeline name
(the LoRA's name, or "gpt-image" for the GPT version), as CIELAB L, a, b. A painter without a colour
there keeps its water as painted. To measure a painter's colour from a folder of its paintings:

uv run pipeline/water.py measure out/some-paintings

The water areas are boiled down from the same OSM extract as builtup.py to data/osm/water.json.
Water data © OpenStreetMap contributors (ODbL).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw

from camera import ROOT, Camera, parse_frame_id

CACHE = ROOT / "data" / "osm" / "water.json"
HEIGHTS = range(176, 198, 2)  # the Vltava in Prague, from Modřany down to Troja, in metres
SIGMA = 40  # colour changes slower than this (px at 1024) are evened out; finer detail stays
MIN_WATER = 0.005  # frames with less OSM water than this share are left as painted

_areas = None


# ---------------------------------------------------------------- where the water is
def water_areas():
    """Every OSM water area in the extract, merged, in S-JTSK metres."""
    global _areas
    if _areas is None:
        if not CACHE.exists():
            _extract()
        _areas = shapely.make_valid(shapely.union_all([shapely.from_wkt(w) for w in json.loads(CACHE.read_text())]))
        shapely.prepare(_areas)
    return _areas


def _extract() -> None:
    import osmium
    from pyproj import Transformer

    from builtup import EXTRACT_URL, OSM, _download
    pbf = OSM / "Prag.osm.pbf"
    if not pbf.exists():
        _download(EXTRACT_URL, pbf)
    to_krovak = Transformer.from_crs(4326, 5514, always_xy=True)
    wkb = osmium.geom.WKBFactory()
    found = []

    class Handler(osmium.SimpleHandler):
        def area(self, a):
            t = a.tags
            if t.get("natural") == "water" or t.get("waterway") == "riverbank" or t.get("landuse") == "reservoir":
                try:
                    g = shapely.from_wkb(wkb.create_multipolygon(a))
                except RuntimeError:  # a broken multipolygon in OSM
                    return
                g = shapely.transform(g, lambda xy: np.column_stack(to_krovak.transform(xy[:, 0], xy[:, 1])))
                found.append(shapely.to_wkt(g.simplify(0.5), rounding_precision=1))

    Handler().apply_file(str(pbf), locations=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(found))


def _polygons(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for part in getattr(g, "geoms", []) for p in _polygons(part)]


def water_mask(cam: Camera, i: int, j: int, z: float, size: int) -> np.ndarray:
    """Where OSM has water in frame (i, j), as size x size 0/1 floats, with the surface at height z."""
    u0, v0, u1, v1 = cam.frame_rect(i, j)
    seen = shapely.Polygon(cam.to_ground([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], z)[:, :2]).buffer(50)
    k = size / cam.frame_px * cam.px_per_m

    def px(coords):
        c = np.asarray(coords)[:, :2]
        uv = cam.to_screen(np.column_stack([c, np.full(len(c), z)]))
        return [((u - u0) * k, (v1 - v) * k) for u, v in uv]

    im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(im)
    for p in _polygons(water_areas().intersection(seen)):
        draw.polygon(px(p.exterior.coords), fill=1)
        for hole in p.interiors:  # islands
            draw.polygon(px(hole.coords), fill=0)
    return np.asarray(im, np.float32)


# ---------------------------------------------------------------- colour
def to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 -> CIELAB (D65)."""
    c = np.asarray(rgb, np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32).T
    xyz /= np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB (D65) -> sRGB 0-255 as uint8."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883], np.float32)
    c = xyz @ np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]], np.float32).T
    c = np.where(c > 0.0031308, 1.055 * np.abs(c) ** (1 / 2.4) - 0.055, 12.92 * c)
    return (np.clip(c, 0, 1) * 255).round().astype(np.uint8)


def _box(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Sum over a window of 2r + 1 along an axis, with zeros beyond the edges."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    s = np.cumsum(np.pad(a, pad), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    return (np.take(s, range(2 * r + 1, 2 * r + 1 + n), axis) - np.take(s, range(n), axis)).astype(np.float32)


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Close to a Gaussian blur over the first two axes (three box blurs)."""
    r = max(1, round((np.sqrt(4 * sigma * sigma + 1) - 1) / 2))
    for _ in range(3):
        a = _box(_box(a, r, 0), r, 1)
    return a


def _grow(m: np.ndarray, r: int) -> np.ndarray:
    return _box(_box(m.astype(np.float32), r, 0), r, 1) > 0.5


def _shrink(m: np.ndarray, r: int) -> np.ndarray:
    return _box(_box(m.astype(np.float32), r, 0), r, 1) > (2 * r + 1) ** 2 - 0.5


def _smooth(lab: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """The colour of the pixels where w > 0, blurred and filled in across the rest."""
    return _blur(lab * w[..., None], sigma) / np.maximum(_blur(w, sigma), 1e-6)[..., None]


def _fit(cam: Camera, i: int, j: int, lab: np.ndarray) -> np.ndarray | None:
    """OSM water at the height that matches the painted water best (at 256 px), or None if too little."""
    small = lab[::lab.shape[0] // 256, ::lab.shape[1] // 256]
    best = None
    for z in HEIGHTS:
        m = water_mask(cam, i, j, z, 256) > 0.5
        if m.mean() < MIN_WATER:
            continue
        core = _shrink(m, 2)
        med = np.median(small[core if core.sum() > 50 else m], axis=0)
        near = np.linalg.norm(small - med, axis=-1) < 15
        ring = _grow(m, 5) & ~m
        score = near[m].mean() - (near[ring].mean() if ring.any() else 0)
        if best is None or score > best[0]:
            best = (score, z)
    return None if best is None else water_mask(cam, i, j, best[1], lab.shape[0])


def water_weight(rgb: np.ndarray, frame_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(Lab picture, how much each pixel is water 0-1, the water's slowly varying colour), or None when
    the frame has too little water or the painting doesn't show water where OSM has it."""
    view, i, j = parse_frame_id(frame_id)
    cam = Camera.load(view)
    k = max(1, rgb.shape[0] // cam.frame_px)
    lab = to_lab(rgb)
    m = _fit(cam, i, j, lab)
    if m is None:
        return None
    m = _grow(m > 0.5, 6 * k)  # room for a water line a few metres off
    core = _shrink(m, 14 * k)
    med = np.median(lab[core if core.sum() > 500 else m], axis=0)
    rough = (np.linalg.norm(lab - med, axis=-1) < 20) & m
    field = _smooth(lab, rough.astype(np.float32), SIGMA * k)
    # close to the water's own colour there: water; far from it: a bridge, a boat, the bank
    w = np.clip((18 - np.linalg.norm(lab - field, axis=-1)) / 8, 0, 1) * m
    w *= _grow(_shrink(w > 0.5, 2 * k), 2 * k)  # drop specks on the banks
    if (w > 0.5).sum() < 0.5 * _shrink(m, 6 * k).sum():
        return None
    return lab, w.astype(np.float32), _smooth(lab, w, SIGMA * k)


def even_water(rgb: np.ndarray, frame_id: str, colour) -> np.ndarray:
    """The painting (H, W, 3 uint8) with its water's slowly varying colour replaced by colour (Lab)."""
    found = water_weight(rgb, frame_id)
    if found is None:
        return rgb
    lab, w, field = found
    out = to_rgb(lab + (np.asarray(colour, np.float32) - field) * w[..., None])
    return np.where(w[..., None] > 0, out, rgb)


def colour_for(pipeline: str | None, colours: dict) -> list[float] | None:
    """The water colour set for a painting's pipeline (project.json "water"), or None to leave it."""
    return next((c for key, c in colours.items() if pipeline and key in pipeline), None)


def colours() -> dict:
    return json.loads((ROOT / "project.json").read_text()).get("water", {})


# ---------------------------------------------------------------- measuring a painter's colour
def measure(folder: Path) -> np.ndarray:
    """The median water colour (Lab) of the paintings in a folder, named by frame id."""
    px = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in (".png", ".webp", ".jpg") or "_f" not in p.stem:
            continue
        found = water_weight(np.asarray(Image.open(p).convert("RGB")), p.stem)
        if found:
            px.append(found[0][found[1] > 0.9])
            print(f"{p.stem}: {(found[1] > 0.5).mean():.0%} water, {[round(float(x), 1) for x in np.median(px[-1], axis=0)]}")
    if not px:
        raise SystemExit("no water in these paintings")
    return np.median(np.concatenate(px), axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("measure", help="median water colour of a folder of paintings, for project.json")
    p.add_argument("folder", type=Path)
    a = ap.parse_args()
    print("water colour (L, a, b):", [round(float(x), 1) for x in measure(a.folder)])


if __name__ == "__main__":
    main()
