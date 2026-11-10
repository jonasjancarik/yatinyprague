"""Coordinator admin tasks.

uv run pipeline/admin.py frames [--plan plan/frames.json]   register planned frames, the sheets they need,
                                                            and the views' cameras
uv run pipeline/admin.py inputs                             upload renders/*.jpg not uploaded yet
uv run pipeline/admin.py asset FILE                         upload a file for clients (prompt embeddings,
                                                            client/paint_client.py, served at /paint_client.py)
uv run pipeline/admin.py volunteer NAME                     create a volunteer token
uv run pipeline/admin.py review [--watch]                   check submitted paintings and volunteers' renders,
                                                            accept/reject them, and update the zoomable map's tiles
uv run pipeline/admin.py mirror [--next]                    how much of the 3D model is mirrored in R2;
                                                            --next copies one more sheet from IPR now
uv run pipeline/admin.py thumbs                             (re)make map thumbnails for accepted frames
uv run pipeline/admin.py tiles                              (re)make every zoomable map tile of every view

Server and admin token come from PIXEL_PRAHA_URL (default http://localhost:8787)
and PIXEL_PRAHA_ADMIN_TOKEN (default: ADMIN_TOKEN in coordinator/.dev.vars).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from camera import ROOT, parse_frame_id, views  # noqa: E402
from checks import judge, judge_match, judge_render, same_render  # noqa: E402
from tiles import MapTiles  # noqa: E402

URL = os.environ.get("PIXEL_PRAHA_URL", "http://localhost:8787").rstrip("/")
# local records and caches are kept per coordinator, so the local test server and the live one don't mix
SERVER = re.sub(r"[^A-Za-z0-9.-]+", "_", URL.split("://", 1)[-1])


def admin_token() -> str:
    if t := os.environ.get("PIXEL_PRAHA_ADMIN_TOKEN"):
        return t
    for line in (ROOT / "coordinator/.dev.vars").read_text().splitlines():
        if line.startswith("ADMIN_TOKEN="):
            return line.split("=", 1)[1].strip()
    sys.exit("No admin token: set PIXEL_PRAHA_ADMIN_TOKEN")


S = requests.Session()
S.headers["authorization"] = f"Bearer {admin_token()}"


def call(method: str, path: str, timeout: float = 120, **kw):
    r = S.request(method, URL + path, timeout=timeout, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path}: {r.status_code} {r.text}")
    return r


def cmd_frames(a):
    frames = json.loads(Path(a.plan).read_text())["frames"]
    sheets = json.loads((Path(a.plan).parent / "sheets.json").read_text())
    call("POST", "/admin/sheets", json=[dict(name=s["name"], file=s["file"], size_mb=s["size_mb"], url=s["url"]) for s in sheets])
    rows = [dict(id=f["id"], view=f["view"], i=f["i"], j=f["j"], priority=f.get("priority", 0), sheets=f["sheets"]) for f in frames]
    for k in range(0, len(rows), 300):  # a few hundred per request keeps each request's database work small
        call("POST", "/admin/frames", json=rows[k:k + 300])
    publish_views()
    print(f"registered {len(frames)} frames and {len(sheets)} sheets")


def publish_views():
    """The views' cameras, for the map page to keep its place when it turns."""
    from pyproj import Transformer
    from plan import OLD_TOWN_SQUARE
    c = json.loads((ROOT / "project.json").read_text())
    lat, lon = OLD_TOWN_SQUARE
    x, y = Transformer.from_crs(4326, 5514, always_xy=True).transform(lon, lat)
    # Old Town Square, in metres from the anchor (east, north): the painting client says where frames are from it
    centre = dict(name="Old Town Square", xy=[round(x - c["anchor"][0], 1), round(y - c["anchor"][1], 1)])
    # frame_px, render_px and z_range let painting clients render frames exactly like render_batch.py
    info = dict(anchor=c["anchor"], elevation_deg=c["elevation_deg"], px_per_m=c["px_per_m"], step_px=c["step_px"],
                frame_px=c["frame_px"], render_px=c["render_px"], z_range=c["z_range"],
                views=[dict(id=v, heading_deg=h) for v, h in c["views"].items()], centre=centre)
    call("PUT", "/admin/views", data=json.dumps(info), headers={"content-type": "application/json"})


def cmd_inputs(a):
    sent_file = ROOT / "renders" / f".uploaded-{SERVER}"
    sent = set(sent_file.read_text().split()) if sent_file.exists() else set()
    n = 0
    for p in sorted((ROOT / "renders").glob("h*_f*_*.jpg")):
        if p.stem in sent or not re.fullmatch(r"h\d+_f-?\d+_-?\d+", p.stem):
            continue
        call("PUT", f"/admin/input/{p.stem}", data=p.read_bytes(), headers={"content-type": "image/jpeg"})
        sent.add(p.stem); n += 1
        sent_file.write_text("\n".join(sorted(sent)))
    print(f"uploaded {n} inputs")


def cmd_asset(a):
    p = Path(a.file)
    call("PUT", f"/admin/asset/{p.name}", data=p.read_bytes())
    print(f"uploaded {p.name}")


def cmd_volunteer(a):
    r = call("POST", "/admin/volunteers", json={"name": a.name}).json()
    print(f"token for {r['name']}: {r['token']}")


def image(path: str) -> Image.Image:
    return Image.open(io.BytesIO(call("GET", path).content)).convert("RGB")


THUMB_PX = 192


def upload_thumb(frame_id: str, painting: Image.Image) -> None:
    """Map thumbnail: the 768 px block this frame owns in the stitched map, shrunk."""
    w = painting.width
    block = painting.crop((w // 8, w // 8, w - w // 8, w - w // 8)).resize((THUMB_PX, THUMB_PX), Image.LANCZOS)
    buf = io.BytesIO()
    block.save(buf, "WEBP", quality=85)
    call("PUT", f"/admin/thumb/{frame_id}", data=buf.getvalue(), headers={"content-type": "image/webp"})


def map_tiles(view: str) -> MapTiles:
    def upload(level, x, y, data):
        call("PUT", f"/admin/tile/{view}/{level}/{x}/{y}", data=data, headers={"content-type": "image/webp"})
    return MapTiles(call("GET", "/api/frames", params={"view": view}).json(), lambda path: call("GET", path).content,
                    upload, ROOT / "data" / "map" / SERVER, view)


def publish_pending() -> None:
    """Retry unfinished publication, including after a restart with no new submissions."""
    pending = call("GET", "/admin/publications").json()
    if not pending:
        return
    for item in pending:
        upload_thumb(item["frame_id"], image(f"/api/painting/{item['result_id']}"))
    by_view: dict[str, set] = {}
    for item in pending:
        view, i, j = parse_frame_id(item["frame_id"])
        by_view.setdefault(view, set()).add((i, j))
    n = sum(map_tiles(view).update(ij) for view, ij in by_view.items())
    call("PUT", "/admin/tile-version")
    # Clear work only after every upload and the viewer notification succeeded.
    # Retrying the whole batch after a failure is safe; no paintings are rejudged.
    call("POST", "/admin/publications/ack", json=pending)
    print(f"published {len(pending)} paintings, updated {n} map tiles", flush=True)


# renders that couldn't be judged yet (no checked neighbour, no second render), with what they were compared to
_waiting: dict[int, str] = {}


def review_renders() -> int:
    """Judge volunteers' renders: against the overlap with neighbouring frames that already have an
    input, or a second render of the same frame by someone else. Check renders must match the input."""
    n = 0
    for r in call("GET", "/admin/renders").json():
        seen = json.dumps([r["neighbours"], r["others"]], sort_keys=True)
        if _waiting.get(r["id"]) == seen:
            continue
        render = image(f"/admin/render/{r['id']}")
        if r["kind"] == "check":
            ok, s = same_render(image(f"/admin/input/{r['frame_id']}"), render)
            verdict, why = ("match", "") if ok else ("mismatch", "differs from the frame's input")
        else:
            verdict, s, why = judge_render(render, [(nb["di"], nb["dj"], image(f"/admin/input/{nb['id']}")) for nb in r["neighbours"]],
                                           [image(f"/admin/render/{o['id']}") for o in r["others"]])
            if verdict is None:
                if r["id"] not in _waiting:
                    print(f"{r['frame_id']:>16} render by {r['name']:<16} waiting: {why}", flush=True)
                _waiting[r["id"]] = seen
                continue
        call("POST", f"/admin/render-verdict/{r['id']}", json={"verdict": verdict, "scores": s})
        _waiting.pop(r["id"], None)
        n += 1
        print(f"{r['frame_id']:>16} {r['kind']:6} by {r['name']:<16} {verdict:9} {s} {why}", flush=True)
        if verdict == "mismatch":
            print(f"           look at /admin/render/{r['id']} and /admin/input/{r['frame_id']} by eye")
    return n


def review_once() -> int:
    publish_pending()
    n_renders = review_renders()
    pending = call("GET", "/admin/submitted").json()
    for r in pending:
        if r["kind"] == "paint":
            painting = image(f"/api/painting/{r['id']}")
            ok, s, why = judge(image(f"/admin/input/{r['frame_id']}"), painting)
            verdict = "accepted" if ok else "rejected"
        else:
            ok, s = judge_match(image(f"/api/painting/{r['accepted_result']}"), image(f"/api/painting/{r['id']}"))
            verdict, why = ("match", "ok") if ok else ("mismatch", "differs from the accepted painting")
        call("POST", f"/admin/verdict/{r['id']}", json={"verdict": verdict, "scores": s})
        print(f"{r['frame_id']:>16} {r['kind']:5} by {r['name']:<16} {verdict:9} {s} {'' if ok else why}", flush=True)
        if verdict == "mismatch":
            print(f"           look at /api/painting/{r['accepted_result']} and /api/painting/{r['id']} by eye")
    publish_pending()
    return len(pending) + n_renders


def cmd_mirror(a):
    if a.next:
        print(call("POST", "/admin/mirror-next", timeout=900).json())  # a sheet is about 1 GB
    names = {0: "not mirrored", 1: "in R2", 2: "removed again (rendered)"}
    for row in call("GET", "/admin/mirror").json():
        print(f"{names.get(row['mirrored'], row['mirrored']):>26}: {row['sheets']} sheets, {row['gb']} GB"
              + (f"  (last error: {row['error']})" if row.get("error") else ""))


def cmd_thumbs(a):
    frames = [f for f in call("GET", "/api/frames").json() if f["status"] == "accepted"]
    for f in frames:
        upload_thumb(f["id"], image(f"/api/painting/{f['r']}"))
    print(f"made {len(frames)} thumbnails")


def cmd_tiles(a):
    n = sum(map_tiles(view).update() for view in views())
    call("PUT", "/admin/tile-version")
    print(f"made {n} map tiles")


def cmd_review(a):
    if a.watch:
        print(f"watching {URL} for new paintings", flush=True)
    while True:
        try:
            n = review_once()
        except (requests.RequestException, RuntimeError) as e:
            if not a.watch:
                raise
            print(f"review interrupted: {e}; retrying in 30 seconds", flush=True)
            time.sleep(30)
            continue
        if not a.watch:
            print(f"reviewed {n}")
            return
        time.sleep(30 if n == 0 else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("frames"); p.add_argument("--plan", default=str(ROOT / "plan/frames.json")); p.set_defaults(fn=cmd_frames)
    p = sub.add_parser("inputs"); p.set_defaults(fn=cmd_inputs)
    p = sub.add_parser("asset"); p.add_argument("file"); p.set_defaults(fn=cmd_asset)
    p = sub.add_parser("volunteer"); p.add_argument("name"); p.set_defaults(fn=cmd_volunteer)
    p = sub.add_parser("review"); p.add_argument("--watch", action="store_true"); p.set_defaults(fn=cmd_review)
    p = sub.add_parser("thumbs"); p.set_defaults(fn=cmd_thumbs)
    p = sub.add_parser("mirror"); p.add_argument("--next", action="store_true"); p.set_defaults(fn=cmd_mirror)
    p = sub.add_parser("tiles"); p.set_defaults(fn=cmd_tiles)
    a = ap.parse_args()
    a.fn(a)
