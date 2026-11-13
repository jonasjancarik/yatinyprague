# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "diffusers>=0.37",
#   "transformers",
#   "accelerate",
#   "peft",
#   "safetensors",
#   "pillow",
#   "requests",
#   "huggingface_hub",
#   "rich>=13",
#   "numpy",
#   "shapely",
# ]
# ///
"""Paint the seam test blocks with several prompts, exactly as the painting client does.

    uv run experiments/prompts/paint_prompts.py [--out out/prompts] [--only A,B]

Same model, LoRA, 4 steps, guidance 1 and seed 0 as the client; only the prompt changes.
Writes out/prompts/<prompt letter>/<frame id>.png and prompts.json. Paintings already there are kept.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "client"))
import paint_client as pc  # noqa: E402

PROMPTS = {
    "A": pc.PROMPT,  # today's prompt
    "B": ("Repaint this 3D map render as mgwarm warm pixel-art map. Every building keeps its exact footprint, "
          "height, roofline and roof colour; every road, tree and open space stays where it is"),
    "C": ("Repaint this 3D map render as mgwarm warm pixel-art map. Every building keeps its exact footprint, "
          "height, roofline and roof colour; every road, tree and open space stays where it is. Terracotta tile "
          "roofs and pale plaster facades, delicate outlines in deeper shades of each local colour"),
    "D": pc.PROMPT + ", with terracotta tile roofs and pale plaster facades",
}
# today's prompt with the LoRA at less than full strength (the client uses 1.0)
SCALES = {"A": 1.0, "S85": 0.85, "S70": 0.7, "S55": 0.55}
for _k in SCALES:
    PROMPTS.setdefault(_k, pc.PROMPT)

# the two seam test blocks (docs/seams-and-water.md) and the Kranner's Fountain frame (docs/landmark-hints.md)
FRAMES = ([f"h0_f{i}_{j}" for i in range(-1, 3) for j in (-1, 0)]
          + [f"h270_f{i}_{j}" for i in range(-2, 1) for j in range(0, 3)]
          + ["h180_f2_-1"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "out/prompts"))
    ap.add_argument("--only", help="comma-separated prompt letters")
    a = ap.parse_args()
    out = Path(a.out)
    letters = a.only.split(",") if a.only else list(PROMPTS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(
        {k: PROMPTS[k] + (f" [LoRA strength {SCALES[k]}]" if SCALES.get(k, 1.0) != 1.0 else "") for k in PROMPTS},
        indent=1, ensure_ascii=False))
    todo = [(k, f) for k in letters for f in FRAMES if not (out / k / f"{f}.png").exists()]
    if not todo:
        print("nothing to paint")
        return

    import torch
    from PIL import Image
    device, name = pc.pick_device()
    print(f"{device} {name}; {len(todo)} paintings to make", flush=True)
    embeds = dict(zip(letters, pc.encode_prompts([PROMPTS[k] for k in letters], device)))
    pipe = pc.load_pipeline(device)
    adapters = pipe.get_active_adapters()
    scale = None
    todo.sort(key=lambda t: -SCALES.get(t[0], 1.0))  # change strength as few times as possible
    for n, (k, f) in enumerate(todo, 1):
        if SCALES.get(k, 1.0) != scale:
            scale = SCALES.get(k, 1.0)
            pipe.set_adapters(adapters, adapter_weights=[scale] * len(adapters))
            print(f"LoRA strength {scale} ({adapters})", flush=True)
        render = Image.open(ROOT / "renders" / f"{f}.jpg").convert("RGB").resize((pc.FRAME_PX, pc.FRAME_PX), Image.LANCZOS)
        t = time.time()
        im = pipe(image=render, prompt_embeds=embeds[k].to(device), width=pc.FRAME_PX, height=pc.FRAME_PX,
                  num_inference_steps=4, guidance_scale=1.0, generator=torch.Generator("cpu").manual_seed(0)).images[0]
        (out / k).mkdir(exist_ok=True)
        im.save(out / k / f"{f}.png")
        if device == "mps":
            torch.mps.empty_cache()
        print(f"{n}/{len(todo)} {k} {f} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
