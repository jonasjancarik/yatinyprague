"""Test trams on live paintings, hidden where the height picture has something in front of them."""
import io, os, sys, math
from pathlib import Path
import numpy as np
import requests
from PIL import Image, ImageDraw
from paths import DATA, OUT, ROOT
from visibility import Frame, track_visibility, samples, street_heights, TRACKS, TOL
URL = os.environ.get("YATINYPRAGUE_URL", "https://pixel-praha.jonas-jancarik.workers.dev").rstrip("/")


def token():
    return os.environ.get("YATINYPRAGUE_ADMIN_TOKEN") or (ROOT / ".secrets/admin_token").read_text().strip()

def live_painting(fid):
    p = DATA / "live" / f"{fid}.webp"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        f = next(f for f in requests.get(URL + "/api/frames", params={"view": fid.split("_")[0]}, timeout=60).json() if f["id"] == fid)
        p.write_bytes(requests.get(f"{URL}/api/painting/{f['r']}", headers={"authorization": f"Bearer {token()}"}, timeout=60).content)
    return np.asarray(Image.open(p).convert("RGB")).copy()

def tram_points(xy, z, s0, length=31.0, width=2.5, height=3.4, step=0.12):
    """Surface points of a box tram along the track samples xy starting at sample s0: (N,3) and colour (N,3)."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    along = np.concatenate([[0], np.cumsum(seg)])
    d = along - along[s0]
    pts, cols = [], []
    for t in np.arange(0, length, step):
        i = np.searchsorted(d, t)
        if i >= len(xy) - 1:
            break
        c = xy[i]; g = z[i]
        tan = xy[i + 1] - xy[i]; tan /= np.linalg.norm(tan) + 1e-9
        nrm = np.array([-tan[1], tan[0]])
        for w in np.arange(-width / 2, width / 2 + 1e-6, step):  # roof
            pts.append([*(c + nrm * w), g + height]); cols.append((235, 235, 225))
        for side, shade in ((-1, 0.75), (1, 0.9)):  # the two long sides
            for h in np.arange(0.3, height, step):
                pts.append([*(c + nrm * side * width / 2), g + h])
                red = np.array([200, 30, 35]) * shade
                cols.append(tuple((red if 1.0 < h < 2.4 and (t % 3.2) > 0.5 else red * 0.55 if 1.0 < h < 2.4 else red).astype(int)))
    return np.array(pts), np.array(cols)

def draw_tram(img, fr, pts, cols, occlude=True):
    """Project the tram's surface points; skip those behind something; nearer points overwrite farther."""
    _, _, back = fr.cam.axes  # 'forward' along the ground; depth = distance towards the camera
    right, up, fwd = fr.cam.axes
    e = math.radians(fr.cam.elevation_deg)
    view_dir = np.array([fwd[0] * math.cos(e), fwd[1] * math.cos(e), -math.sin(e)])  # looking into the scene
    depth = pts @ view_dir  # larger = farther
    order = np.argsort(-depth)  # far first
    p = fr.px(pts)
    h = fr.height_at(p)
    shown = 0
    for n in order:
        x, y = int(round(p[n, 0])), int(round(p[n, 1]))
        if not (0 <= x < img.shape[1] and 0 <= y < img.shape[0]):
            continue
        if occlude and not (h[n] <= pts[n, 2] + TOL):
            continue
        img[y, x] = cols[n]; shown += 1
    return shown

if __name__ == "__main__":
    fid = sys.argv[1]
    fr = Frame(fid)
    base = live_painting(fid)
    vis = track_visibility(fr)
    dots = base.copy()
    for tid, p, z, v in vis:
        for (x, y), s in zip(p.astype(int), v):
            dots[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = (40, 220, 60) if s > 0.66 else (250, 200, 0) if s > 0.01 else (240, 30, 200)
    trams_on, trams_off = base.copy(), base.copy()
    # one tram on every longer track, a third of the way along
    area = fr.seen()
    for tid, line in TRACKS:
        part = line.intersection(area)
        if part.is_empty or part.geom_type != "LineString" or part.length < 60:
            continue
        xy = samples(part)
        z = street_heights(fr, xy)
        if z is None:
            continue
        s0 = len(xy) // 3
        pts, cols = tram_points(xy, z, s0)
        draw_tram(trams_on, fr, pts, cols, occlude=True)
        draw_tram(trams_off, fr, pts, cols, occlude=False)
    out = OUT; out.mkdir(parents=True, exist_ok=True)
    for name, im in (("dots", dots), ("trams", trams_on), ("trams_no_occlusion", trams_off)):
        Image.fromarray(im).save(out / f"{fid}_{name}.png")
    print("done", fid)
