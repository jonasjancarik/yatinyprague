"""Score the paintings from paint_prompts.py and make comparison sheets.

    uv run experiments/prompts/score.py [--out out/prompts]

For each prompt: the reviewer's scores against the 3D render (structure: how well edges line up;
colour change), how much neighbours disagree in their overlap (seam_eval), and how far each
painting moved from today's prompt (A). Writes scores.json, one sheet per frame
(render, then each prompt) and seam_eval's stitched blocks per prompt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import checks  # noqa: E402
import seam_eval  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "out/prompts")
    a = ap.parse_args()
    prompts = json.loads((a.out / "prompts.json").read_text())
    letters = [k for k in prompts if (a.out / k).is_dir()]
    frames = sorted(p.stem for p in (a.out / "A").glob("*.png"))
    render = {f: Image.open(ROOT / "renders" / f"{f}.jpg").convert("RGB").resize((1024, 1024), Image.LANCZOS) for f in frames}
    report = {}
    for k in letters:
        per = {}
        for f in frames:
            p = a.out / k / f"{f}.png"
            if not p.exists():
                continue
            im = Image.open(p).convert("RGB")
            s = checks.scores(render[f], im)
            if k != "A":
                base = np.asarray(Image.open(a.out / "A" / f"{f}.png").convert("RGB"), np.float32)
                s["change_from_A"] = round(float(np.abs(np.asarray(im, np.float32) - base).mean() / 255), 3)
            s["passes"] = checks.judge(render[f], im)[0]
            per[f] = s
        seams = seam_eval.evaluate(a.out / k, a.out / "seams" / k, [64])
        report[k] = {
            "prompt": prompts[k],
            "structure_avg": round(float(np.mean([s["structure"] for s in per.values()])), 3),
            "structure_worst": min(s["structure"] for s in per.values()),
            "colour_change_avg": round(float(np.mean([s["colour_change"] for s in per.values()])), 3),
            "all_pass": all(s["passes"] for s in per.values()),
            "seams": {v: {"disagreement": round(r["disagreement"], 3), "colour": round(r["colour"], 3),
                          "step_64": round(r["64 px fade"]["step"], 2)} for v, r in seams.items()},
            "frames": per,
        }
        if k != "A":
            report[k]["change_from_A_avg"] = round(float(np.mean([s["change_from_A"] for s in per.values()])), 3)
    (a.out / "scores.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

    sheets = a.out / "sheets"
    sheets.mkdir(exist_ok=True)
    cell = 512
    for f in frames:
        ims = [("render", render[f])] + [(k, Image.open(a.out / k / f"{f}.png")) for k in letters if (a.out / k / f"{f}.png").exists()]
        sheet = Image.new("RGB", (cell * len(ims), cell + 28), "white")
        dr = ImageDraw.Draw(sheet)
        for n, (label, im) in enumerate(ims):
            sheet.paste(im.convert("RGB").resize((cell, cell), Image.LANCZOS), (n * cell, 28))
            dr.text((n * cell + 6, 8), f"{f}  {label}", fill="black")
        sheet.save(sheets / f"{f}.jpg", quality=88)

    for k, r in report.items():
        seams = ", ".join(f"{v} disagreement {s['disagreement']:.3f} colour {s['colour']:.3f} step {s['step_64']:.2f}"
                          for v, s in r["seams"].items())
        extra = f", change from A {r['change_from_A_avg']:.3f}" if "change_from_A_avg" in r else ""
        print(f"{k}: structure {r['structure_avg']:.3f} (worst {r['structure_worst']:.3f}), colour change "
              f"{r['colour_change_avg']:.3f}{extra}, all pass {r['all_pass']}\n   {seams}")


if __name__ == "__main__":
    main()
