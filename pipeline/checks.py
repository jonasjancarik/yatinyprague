"""Cheap automatic checks for a volunteer's painting, without any ML model.

- structure: do the edges of the painting line up with the edges of the 3D
  render? A painting of the wrong frame, a shifted one, or random noise scores low.
- copy: is it just the render sent back (maybe recompressed or filtered)?
  The LoRA changes colours a lot, so a real painting stays far from the render
  in colour while keeping its structure.
- match: for spot checks, how close two volunteers' paintings of the same frame are.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

SIZE = 256


def _prep(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0


def _edges(rgb: np.ndarray) -> np.ndarray:
    g = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    blurred = Image.fromarray((mag / (mag.max() + 1e-6) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))
    return np.asarray(blurred, np.float32)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def scores(render: Image.Image, painting: Image.Image) -> dict:
    r, p = _prep(render), _prep(painting)
    return {
        "structure": round(_corr(_edges(r), _edges(p)), 3),
        "colour_change": round(float(np.abs(r - p).mean()), 3),
    }


def match(painting_a: Image.Image, painting_b: Image.Image) -> dict:
    a, b = _prep(painting_a), _prep(painting_b)
    return {
        "structure": round(_corr(_edges(a), _edges(b)), 3),
        "colour_diff": round(float(np.abs(a - b).mean()), 3),
    }


# Thresholds, calibrated with pipeline/calibrate_checks.py on four Prague frames:
# honest paintings score structure 0.73-0.79 and colour change 0.14-0.20; the
# closest fake (a painting shifted 40 px) reached structure 0.41, and filtered
# renders reached colour change 0.04. A 28-step vs 4-step painting of the same
# frame matched at structure 0.80 / colour diff 0.09; paintings of other frames
# at structure < 0.11 / colour diff > 0.24.
# The four views (out/angles, three landmarks x four headings): honest paintings scored
# structure 0.65-0.92 and colour change 0.087-0.178. Views facing sunlit walls (h250, h340)
# change the colours least, because those renders are already bright; filtered renders
# reached colour change 0.056 there, so the colour limit sits between the two.
MIN_STRUCTURE = 0.55
MIN_COLOUR_CHANGE = 0.07
MATCH_MIN_STRUCTURE = 0.6
MATCH_MAX_COLOUR_DIFF = 0.14


def judge(render: Image.Image, painting: Image.Image) -> tuple[bool, dict, str]:
    s = scores(render, painting)
    if s["structure"] < MIN_STRUCTURE:
        return False, s, "doesn't line up with the 3D render"
    if s["colour_change"] < MIN_COLOUR_CHANGE:
        return False, s, "looks like the 3D render sent back unpainted"
    return True, s, "ok"


def judge_match(accepted: Image.Image, check: Image.Image) -> tuple[bool, dict]:
    s = match(accepted, check)
    return s["structure"] >= MATCH_MIN_STRUCTURE and s["colour_diff"] <= MATCH_MAX_COLOUR_DIFF, s
