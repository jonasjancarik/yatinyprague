"""How built-up each frame is, from OpenStreetMap's buildings, so the planner can paint the city before
its forests and fields.

The buildings come from BBBike's OpenStreetMap extract of Prague (updated weekly, about 70 MB),
kept in data/osm/Prag.osm.pbf and boiled down to data/osm/buildings.json; delete both to use a
newer extract. Each building counts as its outline's bounding box at its centre, which is close
enough to compare frames: a frame's share is the building area whose centre falls in the ground
it sees, divided by that ground's area. Building data © OpenStreetMap contributors (ODbL).
"""
from __future__ import annotations

import json

import numpy as np
import osmium
import requests
from pyproj import Transformer
from shapely import STRtree, points
from shapely.geometry import Polygon

from camera import ROOT

OSM = ROOT / "data" / "osm"
EXTRACT_URL = "https://download.bbbike.org/osm/bbbike/Prag/Prag.osm.pbf"
CACHE = OSM / "buildings.json"


def _download(url: str, dest) -> None:
    print(f"downloading {url}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "yatinyprague-planner"}) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.rename(dest)


def buildings() -> np.ndarray:
    """Every building in the extract as rows of S-JTSK x, y and bounding-box area in m²."""
    if CACHE.exists():
        return np.array(json.loads(CACHE.read_text()), np.float64)
    pbf = OSM / "Prag.osm.pbf"
    if not pbf.exists():
        _download(EXTRACT_URL, pbf)
    to_krovak = Transformer.from_crs(4326, 5514, always_xy=True)
    boxes = []

    class Handler(osmium.SimpleHandler):
        def area(self, a):  # closed ways and multipolygon relations, once each
            if "building" not in a.tags:
                return
            lons, lats = [], []
            for ring in a.outer_rings():
                for n in ring:
                    lons.append(n.lon); lats.append(n.lat)
            if lons:
                boxes.append((min(lons), max(lons), min(lats), max(lats)))

    Handler().apply_file(str(pbf), locations=True)
    b = np.array(boxes, np.float64)
    x0, y0 = to_krovak.transform(b[:, 0], b[:, 2])
    x1, y1 = to_krovak.transform(b[:, 1], b[:, 3])
    rows = np.column_stack([(x0 + x1) / 2, (y0 + y1) / 2, np.abs(x1 - x0) * np.abs(y1 - y0)]).round(1)
    CACHE.write_text(json.dumps(rows.tolist()))
    return rows


def built_share(footprints: list[Polygon], b: np.ndarray) -> list[float]:
    """The share of each ground footprint covered by buildings (0-1, roughly)."""
    tree = STRtree(points(b[:, 0], b[:, 1]))
    out = []
    for fp in footprints:
        idx = tree.query(fp, predicate="contains")
        out.append(min(1.0, float(b[idx, 2].sum()) / fp.area) if fp.area else 0.0)
    return out


def tier(share: float, limits: tuple[float, ...]) -> int:
    """0 for the most built-up frames, then 1, 2, ... down to len(limits) for the emptiest."""
    return next((k for k, lim in enumerate(limits) if share >= lim), len(limits))

