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
uv run pipeline/admin.py thumbs [--edition gpt]             (re)make map thumbnails for accepted frames
uv run pipeline/admin.py tiles [--edition gpt]              (re)make every zoomable map tile of every view
uv run pipeline/admin.py repaint [--confirm]                 count the main map's frames painted with an older pipeline;
                                                            --confirm requeues them and clears and rebuilds the map's tiles
uv run pipeline/admin.py gpt-test FRAME... [--out DIR]      paint frames with OpenAI (OPENAI_API_KEY) exactly like
                                                            the GPT edition's clients, and score them like the reviewer
uv run pipeline/admin.py hint FRAME                         list the landmarks in a frame (OpenStreetMap) and mark them
                                                            on its render, out/hints/FRAME.jpg
uv run pipeline/admin.py hint FRAME --pick 1,3 [--preview]  add those landmarks to the frame's prompt, so the model
uv run pipeline/admin.py hint FRAME --text "..." [--preview] paints them right (a fountain, not a tree); --preview
uv run pipeline/admin.py hint FRAME --clear                  paints it here with and without the hint instead
uv run pipeline/admin.py landmarks                          upload every frame's OpenStreetMap landmarks, for the map's
                                                            "report a mistake" form
uv run pipeline/admin.py reports [--all] [--json]           mistakes visitors reported, and their corrections
uv run pipeline/admin.py report ID [--json]                 one report, with its pictures saved in out/reports/
uv run pipeline/admin.py report ID try --hint "..."         have a volunteer "paint" a trial with this hint
uv run pipeline/admin.py report ID use|keep|dismiss         put the checked trial on the map, or close the report
                                                            (the same as the review page, /review; docs/corrections.md)

Everything works on the main map unless --edition gpt names the GPT version (painted with OpenAI's
image model on painters' own API keys).

Server and admin token come from YATINYPRAGUE_URL (default http://localhost:8787)
and YATINYPRAGUE_ADMIN_TOKEN (default: ADMIN_TOKEN in coordinator/.dev.vars).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from camera import ROOT, parse_frame_id, views  # noqa: E402
from checks import judge, judge_match, judge_render, same_render  # noqa: E402
from tiles import MapTiles  # noqa: E402
from tone import tones  # noqa: E402
from water import colours as water_colours  # noqa: E402

URL = os.environ.get("YATINYPRAGUE_URL", "http://localhost:8787").rstrip("/")
# local records and caches are kept per coordinator, so the local test server and the live one don't mix
SERVER = re.sub(r"[^A-Za-z0-9.-]+", "_", URL.split("://", 1)[-1])


def admin_token() -> str:
    if t := os.environ.get("YATINYPRAGUE_ADMIN_TOKEN"):
        return t
    for line in (ROOT / "coordinator/.dev.vars").read_text().splitlines():
        if line.startswith("ADMIN_TOKEN="):
            return line.split("=", 1)[1].strip()
    sys.exit("No admin token: set YATINYPRAGUE_ADMIN_TOKEN")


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
    info = dict(anchor=c["anchor"], grid_north_deg=c.get("grid_north_deg", 0), elevation_deg=c["elevation_deg"], px_per_m=c["px_per_m"], step_px=c["step_px"],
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


def ed(edition: str) -> str:
    """URL part of an edition's map files: '' for the main map, 'gpt/' for the GPT version."""
    return "" if edition == "flux" else edition + "/"


def upload_thumb(frame_id: str, painting: Image.Image, edition: str = "flux") -> None:
    """Map thumbnail: the 768 px block this frame owns in the stitched map, shrunk."""
    w = painting.width
    block = painting.crop((w // 8, w // 8, w - w // 8, w - w // 8)).resize((THUMB_PX, THUMB_PX), Image.LANCZOS)
    buf = io.BytesIO()
    block.save(buf, "WEBP", quality=85)
    call("PUT", f"/admin/thumb/{ed(edition)}{frame_id}", data=buf.getvalue(), headers={"content-type": "image/webp"})


# Both editions paint at 2048 px, twice the base geographic grid resolution.
TILE_SCALE = {"flux": 2, "gpt": 2}
# neighbours cross over within this many px in the middle of their overlap (tiles.seam_weight)
SEAM_FADE = json.loads((ROOT / "project.json").read_text()).get("seam_fade_px")


def map_tiles(view: str, edition: str = "flux") -> MapTiles:
    def upload(level, x, y, data):
        call("PUT", f"/admin/tile/{ed(edition)}{view}/{level}/{x}/{y}", data=data, headers={"content-type": "image/webp"})
    cache = ROOT / "data" / "map" / SERVER / ("" if edition == "flux" else edition)
    return MapTiles(call("GET", "/api/frames", params={"view": view, "edition": edition}).json(),
                    lambda path: call("GET", path).content, upload, cache, view, scale=TILE_SCALE.get(edition, 1),
                    fade=SEAM_FADE, water=water_colours(), tone=tones())


def publish_pending() -> None:
    """Retry unfinished publication, including after a restart with no new submissions."""
    pending = call("GET", "/admin/publications").json()
    if not pending:
        return
    for item in pending:
        upload_thumb(item["frame_id"], image(f"/api/painting/{item['result_id']}"), item.get("edition", "flux"))
    by_view: dict[tuple[str, str], set] = {}
    for item in pending:
        view, i, j = parse_frame_id(item["frame_id"])
        by_view.setdefault((item.get("edition", "flux"), view), set()).add((i, j))
    n = sum(map_tiles(view, edition).update(ij) for (edition, view), ij in by_view.items())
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
        if r["kind"] in ("paint", "correction"):  # a correction's trial is checked like any painting
            painting = image(f"/api/painting/{r['id']}")
            ok, s, why = judge(image(f"/admin/input/{r['frame_id']}"), painting)
            verdict = "accepted" if ok else "rejected"
        else:
            ok, s = judge_match(image(f"/api/painting/{r['accepted_result']}"), image(f"/api/painting/{r['id']}"))
            verdict, why = ("match", "ok") if ok else ("mismatch", "differs from the accepted painting")
        call("POST", f"/admin/verdict/{r['id']}", json={"verdict": verdict, "scores": s})
        kind = r["kind"] if r.get("edition", "flux") == "flux" else r["edition"]
        print(f"{r['frame_id']:>16} {kind:5} by {r['name']:<16} {verdict:9} {s} {'' if ok else why}", flush=True)
        if r["kind"] == "correction" and ok:
            print(f"           a correction waits for you on {URL}/review", flush=True)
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
    frames = [f for f in call("GET", "/api/frames", params={"edition": a.edition}).json() if f["status"] == "accepted"]
    for f in frames:
        upload_thumb(f["id"], image(f"/api/painting/{f['r']}"), a.edition)
    print(f"made {len(frames)} thumbnails")


def cmd_tiles(a):
    n = sum(map_tiles(view, a.edition).update() for view in views())
    call("PUT", "/admin/tile-version")
    print(f"made {n} map tiles")


def cmd_repaint(a):
    """Send frames painted with an older pipeline (the 1024 px paintings) back to be painted again,
    then clear the main map's tiles and rebuild them from what's left. Without --confirm it only counts."""
    plan = call("GET", "/admin/repaint").json()
    for p in plan["painters"]:
        print(f"  {p['frames']:5}  {p['name']}  ({p['pipeline']})")
    print(f"{plan['frames']} frames on the main map were painted with an older pipeline than {plan['pipeline']}")
    if not a.confirm:
        print("nothing changed; run again with --confirm to requeue them and rebuild the map")
        return
    if plan["frames"]:
        n = call("POST", "/admin/repaint", json={"confirm": True}).json()["requeued"]
        print(f"requeued {n} frames; their old paintings stay stored, and their painters lose the credit")
    # The tiles were cut for the old painting size, so the whole pyramid goes, here and on the server.
    cache = ROOT / "data" / "map" / SERVER / "tiles"
    for view in views():
        deleted, cursor = 0, None
        while True:
            r = call("POST", "/admin/clear-tiles", json={"view": view, "cursor": cursor}).json()
            deleted += r["deleted"]
            if not (cursor := r["cursor"]):
                break
        shutil.rmtree(cache / view, ignore_errors=True)
        print(f"{view}: removed {deleted} map tiles", flush=True)
    n = sum(map_tiles(view).update() for view in views())
    call("PUT", "/admin/tile-version")
    print(f"made {n} map tiles from the frames still on the map")


def cmd_gpt_test(a):
    """Paint a few frames with OpenAI on the organiser's key, exactly as the GPT edition's clients would
    (same request, prompt and options), and score them with the reviewer's checks. For trying prompts
    and settings before the edition opens, and for calibrating the checks."""
    sys.path.insert(0, str(ROOT / "client"))
    import paint_client as pc
    key = os.environ.get("OPENAI_API_KEY") or sys.exit("set OPENAI_API_KEY")
    if a.params:
        params = json.loads(Path(a.params).read_text())
    else:
        # the same settings the server hands out (wrangler.jsonc), without claiming a frame
        cfg = json.loads(re.sub(r"^\s*//.*$", "", (ROOT / "coordinator/wrangler.jsonc").read_text(), flags=re.M))["vars"]
        params = dict(api="images/edits", model=cfg["GPT_MODEL"], options={"size": "2048x2048", **json.loads(cfg["GPT_OPTIONS"])},
                      prompt=cfg["GPT_PROMPT"], prices=json.loads(cfg["GPT_PRICES"]), style_url=None)
        style = ROOT / "assets" / "gpt_style.webp"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    painter = pc.OpenAIPainter(key, 1e9, None)
    if not a.params and style.exists():
        painter.styles["local"] = style.read_bytes(); params["style_url"] = "local"
    total = 0.0
    for fid in a.frames:
        src = ROOT / "renders" / f"{fid}.jpg"
        px = pc.gpt_px(params)
        render = Image.open(src).convert("RGB").resize((px, px), Image.LANCZOS)
        buf = io.BytesIO(); render.save(buf, "JPEG", quality=95)
        t = time.time()
        data, cost = painter.paint(buf.getvalue(), params)
        painting = Image.open(io.BytesIO(data)).convert("RGB")
        painting.save(out / f"{fid}.webp", quality=90)
        ok, s, why = judge(render, painting)
        total += cost
        print(f"{fid:>16} {time.time() - t:5.0f} s ${cost:.4f} {'pass' if ok else 'FAIL'} {s} {'' if ok else why}", flush=True)
    print(f"{len(a.frames)} frames, ${total:.3f} in all; paintings in {out}")


def cmd_hint(a):
    """Landmark hints (pipeline/landmarks.py). Only pick landmarks you can see on the render: a hint for
    one hidden behind a building makes the model invent it, often far too large, so try --preview first."""
    from PIL import ImageDraw
    from landmarks import hint_text, in_frame
    out = ROOT / "out" / "hints" / SERVER; out.mkdir(parents=True, exist_ok=True)
    if a.clear:
        r = call("PUT", f"/admin/hint/{a.frame}", json={"hint": None, "embeds": None}).json()
        print(f"{a.frame}: hint removed (frame {r['status']})")
        return
    render = out / f"{a.frame}-render.jpg"
    if not render.exists():
        r = S.get(f"{URL}/admin/input/{a.frame}", timeout=120)
        if r.status_code != 200:
            sys.exit(f"{a.frame} has no 3D render yet, so there's nothing to check landmarks against.")
        render.write_bytes(r.content)
    marks = in_frame(a.frame)
    if not (a.pick or a.text):
        im = Image.open(render).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        for k, m in enumerate(marks, 1):
            x, y, rad = m["px"] * w, m["py"] * h, w // 60
            d.ellipse((x - rad, y - rad, x + rad, y + rad), outline=(255, 40, 40), width=max(3, w // 400))
            d.text((x + rad + 4, y - rad), str(k), fill=(255, 40, 40), font_size=w // 40)
        im.save(out / f"{a.frame}.jpg", quality=90)
        for k, m in enumerate(marks, 1):
            print(f"{k:>3}  {m['desc']}, {m['place']}  ({m['name'][:50]}, osm {m['id']})")
        print(f"\n{len(marks)} landmarks, marked on {out / (a.frame + '.jpg')}. Pick only ones you can see there:\n"
              f"  uv run pipeline/admin.py hint {a.frame} --pick 1 --preview" if marks else f"No landmarks in {a.frame}.")
        return
    if a.text:
        text = a.text
    else:
        try:
            text = hint_text([marks[int(k) - 1] for k in a.pick.split(",")])
        except (ValueError, IndexError):
            sys.exit(f"--pick takes numbers from 1 to {len(marks)}, as listed by: admin.py hint {a.frame}")
    client = ["uv", "run", str(ROOT / "client" / "paint_client.py")]
    print(f"hint: {text}", flush=True)
    if a.preview:
        sheet = out / f"{a.frame}-preview.jpg"
        subprocess.run([*client, "--preview-hint", str(render), str(sheet), "--hint", text], check=True)
        print(f"if the right-hand painting looks right: uv run pipeline/admin.py hint {a.frame} --text {json.dumps(text)}")
        return
    sys.path.insert(0, str(ROOT / "client"))
    import paint_client as pc
    import hashlib
    prompt = pc.prompt_with(text)
    name = "embeds-" + hashlib.sha256(f"{pc.PIPELINE}\n{prompt}".encode()).hexdigest()[:16] + ".safetensors"
    local = ROOT / "data" / "embeds" / name
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([*client, "--export-prompt-embeds", str(local), "--hint", text], check=True)
    call("PUT", f"/admin/asset/{name}", data=local.read_bytes())
    r = call("PUT", f"/admin/hint/{a.frame}", json={"hint": text, "embeds": name}).json()
    print(f"{a.frame}: hint set." + {
        "pending": " It will be painted (again) with it; the map keeps the old painting until then.",
        "claimed": " Someone is painting it right now without the hint: set it again once that painting is accepted.",
        "submitted": " A painting without the hint waits for review: set it again once it is accepted.",
    }.get(r["status"], ""))


def cmd_landmarks(a):
    from landmarks import every_frame
    rows = every_frame(json.loads(Path(a.plan).read_text())["frames"])
    for k in range(0, len(rows), 500):
        call("POST", "/admin/landmarks", json={"rows": rows[k:k + 500], "replace": k == 0})
    print(f"uploaded {len(rows)} landmarks in {len({r['frame_id'] for r in rows})} frames")


REPORT_STATUS = {
    "open": "new, needs a hint", "waiting": "waiting for a volunteer's client", "trying": "a volunteer is making the trial",
    "checking": "the trial waits for the automatic check", "review": "the trial is ready for you to compare",
    "done": "the trial is on the map", "dismissed": "closed",
}


def cmd_reports(a):
    rows = call("GET", "/admin/reports", params={"status": "open,waiting,trying,checking,review,done,dismissed"} if a.all else None).json()
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    for r in rows:
        what = r["descr"] and f"{r['descr']} ({r['landmark_name']})" or f"“{r['note']}”"
        print(f"{r['id']:>4}  {r['frame_id']:<14} {r['status']:<9} {what}")
    print(f"{len(rows)} reports" + ("" if a.all else " that need something; --all for closed ones too")
          + f". Details: uv run pipeline/admin.py report ID, or {URL}/review")


def report_pictures(r: dict) -> dict:
    """The report's pictures, saved for a person or an AI assistant to look at."""
    from PIL import ImageDraw
    out = ROOT / "out" / "reports" / SERVER
    out.mkdir(parents=True, exist_ok=True)
    pics = {}
    render = image(f"/admin/input/{r['frame_id']}").convert("RGB")
    w, h = render.size
    d = ImageDraw.Draw(render)
    for x, y, colour in [(r["x"], r["y"], (255, 40, 40))] + ([(r["px"], r["py"], (60, 140, 255))] if r.get("px") is not None else []):
        rad = w // 50
        d.ellipse((x * w - rad, y * h - rad, x * w + rad, y * h + rad), outline=colour, width=max(3, w // 300))
    pics["render"] = out / f"{r['id']}-render.jpg"
    render.save(pics["render"], quality=90)
    for key, rid in (("painting", r["current_painting"]), ("trial", r.get("trial_result"))):
        if rid:
            pics[key] = out / f"{r['id']}-{key}.jpg"
            image(f"/api/painting/{rid}").convert("RGB").save(pics[key], quality=90)
    return {k: str(v) for k, v in pics.items()}


def cmd_report(a):
    rows = {r["id"]: r for r in call("GET", "/admin/reports", params={"status": "open,waiting,trying,checking,review,done,dismissed"}).json()}
    r = rows.get(a.id) or sys.exit(f"No report {a.id}")
    if a.action == "show":
        r["pictures"] = report_pictures(r)
        if a.json:
            print(json.dumps(r, ensure_ascii=False, indent=1))
            return
        print(f"Report {r['id']} on {r['frame_id']}: {REPORT_STATUS.get(r['status'], r['status'])}")
        if r["descr"]:
            print(f"  the visitor picked: {r['descr']}, {r['place']} ({r['landmark_name']}, osm {r['landmark']})")
        if r["note"]:
            print(f"  the visitor wrote: “{r['note']}”")
        print(f"  hint: {r['hint'] or '(none yet)'}\n  suggested: {r['suggested_hint']}")
        print("  pictures: " + ", ".join(f"{k} {v}" for k, v in r["pictures"].items()))
        print("  the render shows where the visitor tapped (red) and the landmark they picked (blue)")
        return
    body = {"action": a.action}
    if a.action == "try":
        body["hint"] = a.hint or r["hint"] or r["suggested_hint"]
    res = call("POST", f"/admin/report/{a.id}", json=body).json()
    if a.json:
        print(json.dumps(res))
    else:
        print(f"Report {a.id}: {REPORT_STATUS.get(res['status'], res['status'])}" + (f" (hint: {body['hint']})" if a.action == "try" else ""))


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
    p = sub.add_parser("thumbs"); p.add_argument("--edition", default="flux", choices=["flux", "gpt"]); p.set_defaults(fn=cmd_thumbs)
    p = sub.add_parser("mirror"); p.add_argument("--next", action="store_true"); p.set_defaults(fn=cmd_mirror)
    p = sub.add_parser("tiles"); p.add_argument("--edition", default="flux", choices=["flux", "gpt"]); p.set_defaults(fn=cmd_tiles)
    p = sub.add_parser("repaint"); p.add_argument("--confirm", action="store_true"); p.set_defaults(fn=cmd_repaint)
    p = sub.add_parser("gpt-test"); p.add_argument("frames", nargs="+"); p.add_argument("--out", default=str(ROOT / "out" / "gpt"))
    p.add_argument("--params", help="a JSON file of claim params to try instead of the server's (model, options, prompt, ...)")
    p.set_defaults(fn=cmd_gpt_test)
    p = sub.add_parser("landmarks"); p.add_argument("--plan", default=str(ROOT / "plan/frames.json")); p.set_defaults(fn=cmd_landmarks)
    p = sub.add_parser("reports"); p.add_argument("--all", action="store_true"); p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_reports)
    p = sub.add_parser("report"); p.add_argument("id", type=int)
    p.add_argument("action", nargs="?", default="show", choices=["show", "try", "use", "keep", "dismiss"])
    p.add_argument("--hint"); p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_report)
    p = sub.add_parser("hint"); p.add_argument("frame"); p.add_argument("--pick"); p.add_argument("--text")
    p.add_argument("--preview", action="store_true"); p.add_argument("--clear", action="store_true"); p.set_defaults(fn=cmd_hint)
    a = ap.parse_args()
    a.fn(a)
