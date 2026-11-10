"""Stitch every accepted painting into one map image.

uv run pipeline/export_map.py out/map.png [--view h70] [--max-px 16000]

Frames sit on a fixed grid with a 768 px step, so neighbours overlap by 256 px;
the overlap is blended with a linear ramp. Missing frames stay transparent.
For the full city, turn the result into zoomable tiles with
`vips dzsave out/map.png out/map --suffix .webp[Q=86]`.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from admin import SERVER, URL  # noqa: E402  (also loads the admin token)
from camera import ROOT, Camera  # noqa: E402

CACHE = ROOT / "data" / "map" / SERVER / "paintings"  # shared with tiles.py


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--view", default="h70", help="which view to stitch (project.json views)")
    ap.add_argument("--max-px", type=int, default=16000)
    a = ap.parse_args()
    cam = Camera.load()
    F, S = cam.frame_px, cam.step_px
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

    ramp = np.ones(F, np.float32)
    ramp[:ov] = np.linspace(0, 1, ov + 2)[1:-1]
    ramp[-ov:] = ramp[:ov][::-1]
    w = (ramp[:, None] * ramp[None, :])[..., None]

    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    for f in frames:
        p = CACHE / f"{f['id']}_{f['r']}.webp"
        if not p.exists():
            p.write_bytes(requests.get(f"{URL}/api/painting/{f['r']}", timeout=120).content)
        im = np.asarray(Image.open(io.BytesIO(p.read_bytes())).convert("RGB").resize((F, F)), np.float32)
        y, x = (f["j"] - j0) * S, (f["i"] - i0) * S
        acc[y:y + F, x:x + F] += im * w
        wsum[y:y + F, x:x + F] += w
    rgb = np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)
    alpha = (wsum[..., 0] > 0).astype(np.uint8) * 255
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(a.out)
    print(f"wrote {a.out}: {len(frames)} frames, {W}x{H} px")


if __name__ == "__main__":
    main()
