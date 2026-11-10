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
# ]
# ///
"""Paint the angle-test renders exactly like a volunteer's client would (same model,
LoRA, prompt, steps and seed). See angle_test.py.

uv run --script pipeline/angle_paint.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "client"))
import paint_client as pc  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

OUT = ROOT / "out" / "angles"
PARAMS = dict(steps=4, guidance=1.0, seed=0)  # as served by the coordinator


def main() -> None:
    (OUT / "paint").mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted((OUT / "render").glob("*.jpg")) if not (OUT / "paint" / f"{p.stem}.png").exists()]
    if not todo:
        print("nothing to paint"); return
    device, name = pc.pick_device()
    embeds = load_file(ROOT / "assets" / pc.EMBEDS)["prompt_embeds"].to(device)
    pipe = pc.load_pipeline(device)
    for p in todo:
        t = time.time()
        render = Image.open(p).convert("RGB").resize((pc.FRAME_PX, pc.FRAME_PX), Image.LANCZOS)
        out = pipe(image=render, prompt_embeds=embeds, width=pc.FRAME_PX, height=pc.FRAME_PX,
                   num_inference_steps=PARAMS["steps"], guidance_scale=PARAMS["guidance"],
                   generator=torch.Generator("cpu").manual_seed(PARAMS["seed"])).images[0]
        out.save(OUT / "paint" / f"{p.stem}.png")
        pc.log(f"painted {p.stem} in {time.time() - t:.0f} s on {name}")


if __name__ == "__main__":
    main()
