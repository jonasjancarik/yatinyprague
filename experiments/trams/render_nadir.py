"""Top-down height picture over the ground the given frames see: heights/nadir.png + nadir.json (box, m/px)."""
import json, subprocess, sys, tempfile
from pathlib import Path
from shapely.geometry import MultiPoint, box
from paths import DATA, ROOT
from camera import Camera, parse_frame_id
from render_batch import tiles_for, prepared_sheets
OUT = DATA / "heights"; OUT.mkdir(parents=True, exist_ok=True)
plan = {f["id"]: f for f in json.loads((ROOT / "plan/frames.json").read_text())["frames"]}
fs = [plan[i] for i in sys.argv[1:]]
cam = Camera.load(parse_frame_id(fs[0]["id"])[0])
fp = MultiPoint([p for f in fs for p in cam.frame_footprint(f["i"], f["j"])]).convex_hull
x0, y0, x1, y1 = [round(v) for v in fp.bounds]
M = 0.5
objs = tiles_for(box(x0, y0, x1, y1), sorted(set().union(*[set(f["sheets"]) for f in fs]) & prepared_sheets()))
job = dict(objs=objs, offset=list(cam.anchor[:2]), anchor_z=cam.anchor[2], heading_deg=0, elevation_deg=90,
           frame_m=0, render_px=0, out_dir=str(OUT), frames=[], nadir=[x0, y0, x1, y1], m_per_px=M)
with tempfile.TemporaryDirectory() as tmp:
    jp = Path(tmp) / "job.json"; jp.write_text(json.dumps(job))
    print(f"{x1 - x0} x {y1 - y0} m from {len(objs)} tiles", flush=True)
    subprocess.run(["blender", "-b", "-P", str(Path(__file__).parent / "blender_height.py"), "--", str(jp)], check=True,
                   stdout=subprocess.DEVNULL)
(OUT / "nadir.json").write_text(json.dumps(dict(box=[x0, y0, x1, y1], m_per_px=M)))
