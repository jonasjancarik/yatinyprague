"""Height pictures (1024 px, like the paintings) for some frames: uv run render_heights.py h0_f0_-1 ..."""
import json, subprocess, sys, tempfile
from pathlib import Path
from shapely.geometry import MultiPoint
from paths import DATA, ROOT
from camera import Camera, parse_frame_id
from render_batch import tiles_for, prepared_sheets
OUT = DATA / "heights"; OUT.mkdir(parents=True, exist_ok=True)
plan = {f["id"]: f for f in json.loads((ROOT / "plan/frames.json").read_text())["frames"]}
ids = [i for i in sys.argv[1:] if not (OUT / f"{i}.png").exists()]
view = parse_frame_id(ids[0])[0]
cam = Camera.load(view)
fs = [plan[i] for i in ids]
sheets = set().union(*[set(f["sheets"]) for f in fs]) & prepared_sheets()
fp = MultiPoint([p for f in fs for p in cam.frame_footprint(f["i"], f["j"])]).convex_hull
objs = tiles_for(fp, sorted(sheets))
job = dict(objs=objs, offset=list(cam.anchor[:2]), anchor_z=cam.anchor[2], heading_deg=cam.heading_deg,
           elevation_deg=cam.elevation_deg, frame_m=cam.frame_m, render_px=cam.frame_px, out_dir=str(OUT),
           frames=[dict(id=f["id"], u=cam.frame_center(f["i"], f["j"])[0], v=cam.frame_center(f["i"], f["j"])[1]) for f in fs])
with tempfile.TemporaryDirectory() as tmp:
    jp = Path(tmp) / "job.json"; jp.write_text(json.dumps(job))
    print(f"{len(fs)} frames from {len(objs)} tiles", flush=True)
    subprocess.run(["blender", "-b", "-P", str(Path(__file__).parent / "blender_height.py"), "--", str(jp)], check=True)
