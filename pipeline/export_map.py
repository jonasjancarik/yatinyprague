"""Stitch every accepted painting into one map image.

uv run pipeline/export_map.py out/map.png [--view h0] [--max-px 16000] [--fade 64|none] [--as-painted]

2048 paintings sit on the fixed geographic grid with a 1536 px step and 512 px overlap;
like on the map, neighbours cross over within project.json's seam_fade_px in the middle of
their overlap (tiles.seam_weight; --fade sets another width, --fade none blends across all of it). Water is evened out to one colour per painter first,
like on the map (water.py; --as-painted leaves it). Missing frames stay transparent.
For the full city, turn the result into zoomable tiles with
`vips dzsave out/map.png out/map --suffix .webp[Q=86]`.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from admin import SERVER, URL  # noqa: E402  (also loads the admin token)
from camera import ROOT, Camera  # noqa: E402
from tiles import seam_weight  # noqa: E402
from water import colour_for, colours, even_water  # noqa: E402

CACHE = ROOT / "data" / "map" / SERVER / "paintings"  # shared with tiles.py


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--view", default="h0", help="which view to stitch (project.json views)")
    ap.add_argument("--max-px", type=int, default=16000)
    ap.add_argument("--fade", default=json.loads((ROOT / "project.json").read_text()).get("seam_fade_px"),
                    type=lambda v: None if v == "none" else int(v),
                    help="cross over between neighbours within this many px in the middle of their overlap "
                         "(default: seam_fade_px in project.json, like the map); none blends across all of it")
    ap.add_argument("--as-painted", action="store_true", help="leave each painting's water as painted")
    a = ap.parse_args()
    water = {} if a.as_painted else colours()
    cam = Camera.load()
    scale = json.loads((ROOT / "project.json").read_text())["paint"]["size"] // cam.frame_px
    F, S = cam.frame_px * scale, cam.step_px * scale
    ov = F - S

    frames = [f for f in requests.get(URL + "/api/frames", params={"view": a.view}, timeout=60).json()
              if f["status"] == "accepted"]
    if not frames:
        sys.exit("no accepted frames yet")
    CACHE.mkdir(parents=True, exist_ok=True)
    i0, j0 = min(f["i"] for f in frames), min(f["j"] for f in frames)
    W = (max(f["i"] for f in frames) - i0) * S + F
    H = (max(f["j"] for f in frames) - j0) * S + F
    if max(W, H) > a.max_px:
        sys.exit(f"map would be {W}x{H} px; raise --max-px or export in parts")

    w = seam_weight(F, ov, None if a.fade is None else a.fade * scale)

    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    for f in frames:
        p = CACHE / f"{f['id']}_{f['r']}.webp"
        if not p.exists():
            p.write_bytes(requests.get(f"{URL}/api/painting/{f['r']}", timeout=120).content)
        im = np.asarray(Image.open(io.BytesIO(p.read_bytes())).convert("RGB").resize((F, F)))
        if (colour := colour_for(f.get("pipeline"), water)) is not None:
            im = even_water(im, f["id"], colour)
        im = im.astype(np.float32)
        y, x = (f["j"] - j0) * S, (f["i"] - i0) * S
        acc[y:y + F, x:x + F] += im * w
        wsum[y:y + F, x:x + F] += w
    rgb = np.clip(acc / np.maximum(wsum, 1e-12), 0, 255).astype(np.uint8)
    alpha = (wsum[..., 0] > 0).astype(np.uint8) * 255
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(a.out)
    print(f"wrote {a.out}: {len(frames)} frames, {W}x{H} px")


if __name__ == "__main__":
    main()
