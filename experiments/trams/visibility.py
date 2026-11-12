"""Which parts of the tram tracks a viewer can see in each frame, from the frame's height picture.

The street height under each track point comes from a top-down height picture (see street_heights).
A tram standing there is hidden at a given height h above the street wherever the frame's height
picture shows something higher than the tram at that pixel: a building or tree in front of it.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import shapely
from paths import DATA
from camera import Camera, parse_frame_id
from heights import load

TRACKS = [(t["id"], shapely.from_wkt(t["wkt"])) for t in json.loads((DATA / "tracks.json").read_text())]
ZS = np.arange(175, 260, 0.25)
TOL = 0.75  # m

class Frame:
    def __init__(self, fid, size=1024):
        self.fid = fid
        view, self.i, self.j = parse_frame_id(fid)
        self.cam = Camera.load(view)
        self.u0, self.v0, self.u1, self.v1 = self.cam.frame_rect(self.i, self.j)
        self.k = size / self.cam.frame_px * self.cam.px_per_m
        self.H = load(fid)
        self.size = size

    def px(self, xyz):
        uv = self.cam.to_screen(xyz)
        return np.column_stack([(uv[:, 0] - self.u0) * self.k, (self.v1 - uv[:, 1]) * self.k])

    def height_at(self, p):
        """Height picture at pixel positions p (N, 2); nan outside the frame."""
        x, y = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < self.size) & (y < self.size)
        out = np.full(len(p), np.nan)
        out[ok] = self.H[y[ok], x[ok]]
        return out

    def seen(self):
        """Ground under the frame (generous), for picking tracks."""
        c = [(self.u0, self.v0), (self.u1, self.v0), (self.u1, self.v1), (self.u0, self.v1)]
        return shapely.MultiPoint(np.vstack([self.cam.to_ground(c, z)[:, :2] for z in (175, 260)])).convex_hull

def samples(line, step=0.5):
    n = max(2, int(line.length / step))
    return np.array([line.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n)])

_nadir = None
def street_heights(fr, xy):
    """Street height under each track point, from the top-down height picture (bridge decks, not the
    water under them). Trees and overhead wires over the track are dropped by taking a low percentile
    of the heights along ~10 m of track."""
    global _nadir
    if _nadir is None:
        meta = json.loads((DATA / "heights" / "nadir.json").read_text())
        _nadir = (load("nadir"), meta["box"], meta["m_per_px"])
    H, (x0, y0, x1, y1), m = _nadir
    c = np.clip(((xy[:, 0] - x0) / m).astype(int), 0, H.shape[1] - 1)
    r = np.clip(((y1 - xy[:, 1]) / m).astype(int), 0, H.shape[0] - 1)
    z = H[r, c]
    ok = ~np.isnan(z)
    if ok.sum() < 3:
        return None
    w = 10  # samples are 0.5 m apart
    out = np.array([np.nanpercentile(z[max(0, k - w):k + w + 1], 20) if ok[max(0, k - w):k + w + 1].any() else np.nan
                    for k in range(len(z))])
    s = np.arange(len(z)); good = ~np.isnan(out)
    return np.interp(s, s[good], out[good])

def track_visibility(fr, heights=(0.5, 1.75, 3.0)):
    """[(osm id, pixel positions (N, 2), street z (N,), visible share (N,))] for tracks in the frame."""
    out = []
    area = fr.seen()
    for tid, line in TRACKS:
        if not line.intersects(area):
            continue
        xy = samples(line.intersection(area) if line.intersection(area).geom_type == "LineString" else line)
        z = street_heights(fr, xy)
        if z is None:
            continue
        p = fr.px(np.column_stack([xy, z]))
        inside = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < fr.size) & (p[:, 1] < fr.size)
        vis = np.zeros(len(xy))
        for h in heights:
            ph = fr.px(np.column_stack([xy, z + h]))
            vis += fr.height_at(ph) <= z + h + TOL
        out.append((tid, p[inside], z[inside], vis[inside] / len(heights)))
    return out

if __name__ == "__main__":
    fr = Frame(sys.argv[1])
    for tid, p, z, v in track_visibility(fr):
        if len(p):
            print(tid, len(p), "samples, street", round(float(np.median(z)), 1), "m, visible", f"{v.mean():.0%}")
