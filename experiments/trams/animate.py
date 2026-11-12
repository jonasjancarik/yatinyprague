"""A short animation of trams driving along every track of one frame, hidden behind what's in front."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from paths import OUT
from visibility import Frame, samples, street_heights, TRACKS
from draw import tram_points, draw_tram, live_painting
fid, box = sys.argv[1], tuple(int(v) for v in sys.argv[2].split(","))
fr = Frame(fid); area = fr.seen(); base = live_painting(fid)
lines = []
for tid, line in TRACKS:
    part = line.intersection(area)
    if part.is_empty or part.geom_type != "LineString" or part.length < 80:
        continue
    xy = samples(part); z = street_heights(fr, xy)
    if z is not None:
        lines.append((xy, z))
N = 36
frames = []
for t in range(N):
    img = base.copy()
    for xy, z in lines:
        s0 = int((len(xy) - 70) * t / N)  # 0.5 m samples; leave room for a 31 m tram
        pts, cols = tram_points(xy, z, s0, step=0.15)
        draw_tram(img, fr, pts, cols)
    frames.append(Image.fromarray(img).crop(box).resize(((box[2] - box[0]) * 3 // 2, (box[3] - box[1]) * 3 // 2), Image.NEAREST))
OUT.mkdir(parents=True, exist_ok=True)
out = OUT / f"{fid}_trams.gif"
frames[0].save(out, save_all=True, append_images=frames[1:], duration=110, loop=0, optimize=True)
print(out, len(lines), "tracks")
