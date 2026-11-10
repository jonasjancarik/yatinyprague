"""Plan the frame grids for an area and work out which IPR mesh sheets each frame needs.

uv run pipeline/plan.py areas/praha.json
  -> plan/frames.json  (every frame of every view: id, view, i, j, priority, the sheets it needs)
  -> plan/sheets.json  (every needed sheet: name, download link, size, outline)

Each view (project.json "views") has its own grid. Built-up frames are painted first, in all four
views together, and forests and fields last: frames fall into tiers by how much of the ground they
see is covered by buildings (builtup.py, from OpenStreetMap), and within a tier nearer the centre
comes first.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import requests
from pyproj import Transformer
from shapely.geometry import MultiPoint, Point, Polygon, box, shape

sys.path.insert(0, str(Path(__file__).parent))
from builtup import buildings, built_share, tier  # noqa: E402
from camera import ROOT, Camera, frame_id, views  # noqa: E402

SHEETS_URL = ("https://services5.arcgis.com/SBTXIEUGWbqzUecw/arcgis/rest/services/"
              "3D_mesh_klad/FeatureServer/0/query")
OLD_TOWN_SQUARE = (50.0870, 14.4208)  # where painting starts unless the area names its own centre
# a frame whose ground is at least this share buildings is in tier 0, then 1, ...; the rest come last
BUILT_TIERS = (0.10, 0.03)
TIER_GAP = 1_000_000  # more metres than any frame is from the centre, so tiers never mix


def fetch_sheets(bounds) -> list[dict]:
    x0, y0, x1, y1 = bounds
    params = dict(geometry=f"{x0},{y0},{x1},{y1}", geometryType="esriGeometryEnvelope", inSR=5514,
                  spatialRel="esriSpatialRelIntersects", outSR=5514, returnGeometry="true", f="json",
                  outFields="CML,file_name,file_size_MB,direct_download_url", resultRecordCount=2000)
    d = requests.get(SHEETS_URL, params=params, timeout=60).json()
    if d.get("exceededTransferLimit"):
        sys.exit("The sheet index returned only part of the sheets; page through it before planning this area.")
    feats = d["features"]
    out = []
    for f in feats:
        a = f["attributes"]
        out.append(dict(name=a["CML"], file=a["file_name"], size_mb=round(a["file_size_MB"], 1),
                        url=a["direct_download_url"], ring=f["geometry"]["rings"][0]))
    return out


def grid(cam: Camera, ground: Polygon) -> list[tuple[int, int]]:
    """Frames (i, j) whose owned block covers part of the area on screen."""
    z_mid = 200.0  # a typical ground height
    scr = Polygon(cam.to_screen([(x, y, z_mid) for x, y in ground.exterior.coords]))
    u0, v0, u1, v1 = scr.bounds
    s = cam.step_m
    return [(i, j) for j in range(int(-v1 // s) - 1, int(-v0 // s) + 2)
            for i in range(int(u0 // s) - 1, int(u1 // s) + 2)
            if box(*cam.frame_rect(i, j, owned=True)).intersects(scr)]


def main(area_path: str, z_range=None, out_name: str = "frames.json") -> None:
    from dataclasses import replace
    area = json.loads(Path(area_path).read_text())
    to_krovak = Transformer.from_crs(4326, 5514, always_xy=True)
    ground = Polygon([to_krovak.transform(lon, lat) for lat, lon in area["lat_lon"]])

    cams = {}
    for view in views():
        cam = Camera.load(view)
        cams[view] = replace(cam, z_range=tuple(z_range)) if z_range else cam
    footprints = {(view, i, j): MultiPoint(cam.frame_footprint(i, j)).convex_hull
                  for view, cam in cams.items() for i, j in grid(cam, ground)}
    allfp = MultiPoint([p for fp in footprints.values() for p in fp.exterior.coords])
    sheets = fetch_sheets(allfp.bounds)
    sheet_polys = {sh["name"]: Polygon(sh["ring"]) for sh in sheets}

    # Volunteers get the most built-up frames first (every view alike), and within a tier the ones
    # nearest the centre: priority is minus the distance in metres from the frame's middle (on the ground) to the area's
    # centre, minus TIER_GAP for every tier before the frame's own, so higher means sooner.
    b = buildings()
    share = dict(zip(footprints, built_share(list(footprints.values()), b)))
    clat, clon = area.get("centre_lat_lon", OLD_TOWN_SQUARE)
    centre = Point(to_krovak.transform(clon, clat))

    out_frames, used = [], set()
    for (view, i, j), fp in footprints.items():
        need = sorted(n for n, p in sheet_polys.items() if p.intersects(fp))
        used.update(need)
        cam = cams[view]
        mid = Point(cam.to_ground(cam.frame_center(i, j), 200.0)[0, :2])
        out_frames.append(dict(id=frame_id(view, i, j), view=view, i=i, j=j,
                               built=round(share[(view, i, j)], 3),
                               priority=-round(mid.distance(centre)) - tier(share[(view, i, j)], BUILT_TIERS) * TIER_GAP,
                               sheets=need))
    out_frames.sort(key=lambda f: -f["priority"])

    plan = ROOT / "plan"; plan.mkdir(exist_ok=True)
    (plan / out_name).write_text(json.dumps(dict(area=area["name"], frames=out_frames), indent=1))
    # download order: sheets needed by the most central frames first
    first_need = {}
    for f in out_frames:
        for n in f["sheets"]:
            first_need.setdefault(n, len(first_need))
    used_sheets = sorted((sh for sh in sheets if sh["name"] in used), key=lambda sh: first_need[sh["name"]])
    (plan / "sheets.json").write_text(json.dumps(used_sheets, indent=1))
    gb = sum(sh["size_mb"] for sh in used_sheets) / 1024
    print(f"{area['name']}: {ground.area/1e6:.1f} km², {len(out_frames)} frames in {len(cams)} views, "
          f"{len(used_sheets)} mesh sheets ({gb:.0f} GB to download)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("area", nargs="?", default=str(ROOT / "areas/praha.json"))
    ap.add_argument("--z-range", nargs=2, type=float, metavar=("LOW", "HIGH"),
                    help="lowest/highest point that can show up in a frame (default from project.json)")
    ap.add_argument("--out", default="frames.json")
    a = ap.parse_args()
    main(a.area, a.z_range, a.out)
