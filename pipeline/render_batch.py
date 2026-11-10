"""Render input frames for every planned frame whose mesh sheets are prepared.

uv run pipeline/render_batch.py [--plan plan/frames.json] [--only h0_f2_1 ...] [--allow-missing]

Writes renders/<frame id>.jpg (2048 px, project.json render_px), for every view whose frames are ready. Frames that already have a render are
skipped, so it can be stopped and re-run. --allow-missing renders frames even
when some of their sheets aren't downloaded yet (those parts come out dark); use
it only for testing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image
from shapely.geometry import MultiPoint, box

sys.path.insert(0, str(Path(__file__).parent))
from camera import ROOT, Camera, views  # noqa: E402

SHEETS = ROOT / "data" / "sheets"
RENDERS = ROOT / "renders"
BLENDER = "blender"


def tiles_for(footprint, sheet_names):
    objs = []
    for name in sheet_names:
        d = SHEETS / name
        if not (d / "tiles.json").exists():
            continue
        for fn, t in json.loads((d / "tiles.json").read_text()).items():
            if box(t["min"][0], t["min"][1], t["max"][0], t["max"][1]).intersects(footprint):
                objs.append(str(d / fn))
    return objs


def prepared_sheets() -> set[str]:
    return {p.name for p in SHEETS.iterdir() if (p / "tiles.json").exists()} if SHEETS.exists() else set()


def rendered(frame: dict) -> bool:
    return (RENDERS / f"{frame['id']}.jpg").exists()


def main(argv=None) -> int:
    """Returns how many frames it rendered."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(ROOT / "plan/frames.json"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)

    cams = {v: Camera.load(v) for v in views()}
    frames = json.loads(Path(a.plan).read_text())["frames"]
    have = prepared_sheets()
    todo = []
    for f in frames:
        if a.only and f["id"] not in a.only:
            continue
        if (RENDERS / f"{f['id']}.jpg").exists():
            continue
        missing = set(f["sheets"]) - have
        if missing and not (a.allow_missing and set(f["sheets"]) & have):
            continue
        todo.append(f)
    if not todo:
        print("nothing to render"); return 0

    # one Blender run per view and set of sheets, loading only the tiles those frames can see
    groups = defaultdict(list)
    for f in todo:
        groups[(f["view"], tuple(sorted(set(f["sheets"]) & have)))].append(f)
    RENDERS.mkdir(exist_ok=True)
    for (view, sheets), fs in groups.items():
        cam = cams[view]
        fp = MultiPoint([p for f in fs for p in cam.frame_footprint(f["i"], f["j"])]).convex_hull
        objs = tiles_for(fp, sheets)
        with tempfile.TemporaryDirectory() as tmp:
            job = dict(objs=objs, offset=list(cam.anchor[:2]), anchor_z=cam.anchor[2],
                       heading_deg=cam.heading_deg, elevation_deg=cam.elevation_deg,
                       frame_m=cam.frame_m, render_px=cam.render_px, out_dir=tmp,
                       frames=[dict(id=f["id"], u=cam.frame_center(f["i"], f["j"])[0],
                                    v=cam.frame_center(f["i"], f["j"])[1]) for f in fs])
            jp = Path(tmp) / "job.json"; jp.write_text(json.dumps(job))
            print(f"rendering {len(fs)} {view} frames from {len(objs)} tiles of sheets {', '.join(sheets)}", flush=True)
            subprocess.run([BLENDER, "-b", "-P", str(ROOT / "pipeline/blender_render.py"), "--", str(jp)],
                           check=True, stdout=subprocess.DEVNULL)
            for f in fs:
                im = Image.open(Path(tmp) / f"{f['id']}.png").convert("RGB")
                im.save(RENDERS / f"{f['id']}.jpg", quality=92)  # full size; painters shrink it as they need
                print("  ", f["id"], flush=True)
    return len(todo)


if __name__ == "__main__":
    main()
