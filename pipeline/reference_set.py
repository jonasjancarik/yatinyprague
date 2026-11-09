"""Build a visual comparison from the frozen Prague reference images; no GPU needed.

uv run pipeline/reference_set.py [--paint-dir out/new-recipe] [--out out/reference]

Candidate images use the manifest's IDs (r0_c0.png, etc.). The script refuses
missing/extra frames or resized candidates, and verifies the frozen assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from camera import ROOT
from checks import scores


def build(paint_dir: Path | None, out: Path) -> None:
    root = ROOT / "references" / "prague-centre"
    manifest = json.loads((root / "manifest.json").read_text())
    frames = manifest["frames"]
    candidates = {}
    if paint_dir:
        for p in paint_dir.iterdir():
            if p.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
                if p.stem in candidates:
                    raise ValueError(f"Two candidate images have the ID {p.stem}")
                candidates[p.stem] = p
        expected = {f["id"] for f in frames}
        if set(candidates) != expected:
            raise ValueError(f"Candidate IDs differ: missing {sorted(expected - candidates.keys())}; extra {sorted(candidates.keys() - expected)}")

    size = manifest["frame_px"]
    cols = 3 if paint_dir else 2
    sheet = Image.new("RGB", (cols * size, len(frames) * (size + 40)), "white")
    draw = ImageDraw.Draw(sheet)
    report = {"reference": manifest["name"], "baseline_note": manifest["baseline_note"], "frames": []}
    for row, frame in enumerate(frames):
        images = []
        for kind in ("render", "baseline"):
            asset = frame[kind]
            path = root / asset["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != asset["sha256"]:
                raise ValueError(f"Frozen reference changed: {path}")
            im = Image.open(path).convert("RGB")
            if im.size != (size, size):
                raise ValueError(f"Expected {size} x {size}: {path}")
            images.append(im)
        record = {"id": frame["id"], "baseline": scores(images[0], images[1])}
        if paint_dir:
            candidate = Image.open(candidates[frame["id"]]).convert("RGB")
            if candidate.size != (size, size):
                raise ValueError(f"Expected {size} x {size}: {candidates[frame['id']]}")
            images.append(candidate)
            record["candidate"] = scores(images[0], candidate)
        report["frames"].append(record)
        for col, im in enumerate(images):
            y = row * (size + 40)
            label = ("3D render", "Existing illustration", "Candidate")[col]
            draw.text((col * size + 12, y + 12), f"{frame['id']} - {label}", fill="black", font_size=24)
            sheet.paste(im, (col * size, y + 40))

    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / "comparison.jpg", quality=95)
    (out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out / 'comparison.jpg'} and {out / 'scores.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paint-dir", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "reference")
    args = ap.parse_args()
    build(args.paint_dir, args.out)
