"""Test whether the map works from other angles: render a few landmarks from several
camera headings, paint them (angle_paint.py), and put everything on one sheet.

uv run pipeline/angle_test.py render          -> out/angles/render/<spot>_h<heading>.jpg
uv run --script pipeline/angle_paint.py        -> out/angles/paint/<spot>_h<heading>.png
uv run pipeline/angle_test.py sheet           -> out/angles/comparison.jpg

Frames are centred on each landmark rather than on the map grid, with the map's usual
tilt and scale. Only the heading changes. The sheets they need must be prepared
(fetch_sheets.py).
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from shapely.geometry import MultiPoint

sys.path.insert(0, str(Path(__file__).parent))
from camera import ROOT, Camera  # noqa: E402
from render_batch import BLENDER, tiles_for  # noqa: E402

HEADINGS = [70, 160, 250, 340]  # today's view, then 90° steps
# name: (lon, lat, ground height in m above sea level, height range that can show up)
SPOTS = {
    "old-town-square": (14.4213, 50.0875, 195, (180, 300)),
    "prague-castle": (14.4005, 50.0910, 255, (230, 350)),
    "zizkov-tower": (14.4511, 50.0810, 260, (230, 480)),
}
OUT = ROOT / "out" / "angles"
SHEETS = ROOT / "data" / "sheets"


def render() -> None:
    base = Camera.load()
    to_jtsk = Transformer.from_crs(4326, 5514, always_xy=True)
    have = [p.name for p in SHEETS.iterdir() if (p / "tiles.json").exists()]
    (OUT / "render").mkdir(parents=True, exist_ok=True)
    for name, (lon, lat, z, zr) in SPOTS.items():
        x, y = to_jtsk.transform(lon, lat)
        frames, pts = [], []
        for h in HEADINGS:
            if (OUT / "render" / f"{name}_h{h}.jpg").exists():
                continue
            cam = dataclasses.replace(base, heading_deg=h, z_range=zr)
            u, v = cam.to_screen([[x, y, z]])[0]
            half = cam.frame_m / 2
            corners = [(u - half, v - half), (u + half, v - half), (u + half, v + half), (u - half, v + half)]
            pts += [p for zz in zr for p in cam.to_ground(corners, zz)[:, :2]]
            frames.append((h, float(u), float(v)))
        if not frames:
            continue
        objs = tiles_for(MultiPoint(pts).convex_hull, have)
        # one Blender run per heading: the camera's heading is per job
        for h, u, v in frames:
            with tempfile.TemporaryDirectory() as tmp:
                job = dict(objs=objs, offset=list(base.anchor[:2]), anchor_z=base.anchor[2], heading_deg=h,
                           elevation_deg=base.elevation_deg, frame_m=base.frame_m, render_px=base.render_px,
                           out_dir=tmp, frames=[dict(id="f", u=u, v=v)])
                jp = Path(tmp) / "job.json"
                jp.write_text(json.dumps(job))
                print(f"rendering {name} at {h}° from {len(objs)} tiles", flush=True)
                subprocess.run([BLENDER, "-b", "-P", str(ROOT / "pipeline/blender_render.py"), "--", str(jp)],
                               check=True, stdout=subprocess.DEVNULL)
                im = Image.open(Path(tmp) / "f.png").convert("RGB")
                im.resize((base.frame_px, base.frame_px), Image.LANCZOS).save(
                    OUT / "render" / f"{name}_h{h}.jpg", quality=92)


def sheet(cell: int = 512) -> None:
    font = ImageFont.load_default(size=28)
    rows = []
    for name in SPOTS:
        for kind in ("render", "paint"):
            rows.append((name, kind))
    W, H = 220 + cell * len(HEADINGS), 50 + cell * len(rows)
    out = Image.new("RGB", (W, H), (24, 22, 20))
    d = ImageDraw.Draw(out)
    for c, h in enumerate(HEADINGS):
        d.text((220 + c * cell + 10, 10), f"heading {h}°" + (" (today)" if h == 70 else ""), fill="white", font=font)
    for r, (name, kind) in enumerate(rows):
        y = 50 + r * cell
        d.text((10, y + cell // 2 - 30), f"{name}\n{kind}", fill="white", font=ImageFont.load_default(size=22))
        for c, h in enumerate(HEADINGS):
            p = OUT / kind / f"{name}_h{h}.{'jpg' if kind == 'render' else 'png'}"
            if p.exists():
                out.paste(Image.open(p).convert("RGB").resize((cell, cell), Image.LANCZOS), (220 + c * cell, y))
    out.save(OUT / "comparison.jpg", quality=88)
    print("wrote", OUT / "comparison.jpg")


if __name__ == "__main__":
    {"render": render, "sheet": sheet}[sys.argv[1]]()
