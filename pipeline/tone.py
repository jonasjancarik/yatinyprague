"""Colour and tone adjustment of paintings for the map's tiles: warmth, saturation and one tone curve
(brightness, contrast, shadows, midtones, highlights), each -100..100 with 0 leaving it as painted.

Set per pipeline in project.json "tone", like "water": the key is a part of the pipeline name.
It changes only what the map shows; the paintings stored by the coordinator, and the checks that
compare them, stay as the model painted them. The tile builder applies it to the original painting
(after evening out its water) every time it builds a tile, so changing the numbers and rebuilding
with `admin.py tiles` never adjusts an already adjusted picture.

The maths matches the sliders on the comparison page we tuned the numbers on: an SVG filter in sRGB,
a warmth colour matrix, then a saturation matrix, then a 65-point tone table, clamped after each step.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("warmth", "saturation", "brightness", "contrast", "shadows", "midtones", "highlights")


def tones() -> dict:
    return json.loads((ROOT / "project.json").read_text()).get("tone", {})


def tone_for(pipeline: str | None, settings: dict) -> dict | None:
    """The adjustment set for a painting's pipeline, or None to leave it as painted."""
    t = next((s for key, s in settings.items() if pipeline and key in pipeline), None)
    return t if t and any(t.get(k, 0) for k in KEYS) else None


def curve(x: np.ndarray, v: dict) -> np.ndarray:
    x = x + 0.25 * v["brightness"]
    c = v["contrast"]
    x = 0.5 + (x - 0.5) * (1 + 1.2 * c if c >= 0 else 1 + 0.7 * c)
    x = np.clip(x, 0, 1)
    x = x ** (2.0 ** -v["midtones"])
    x = x + 0.25 * v["shadows"] * (1 - x) ** 2 * (1 - x * 0.5)
    x = x + 0.25 * v["highlights"] * x ** 2 * (0.5 + x * 0.5)
    return np.clip(x, 0, 1)


def adjust(rgb: np.ndarray, setting: dict) -> np.ndarray:
    """An adjusted copy of an RGB uint8 picture."""
    v = {k: setting.get(k, 0) / 100 for k in KEYS}
    x = rgb.astype(np.float32) / 255
    w = v["warmth"]
    x = np.clip(x * np.array([1 + 0.18 * w, 1 + 0.04 * w, 1 - 0.22 * w], np.float32), 0, 1)
    s = 1 + v["saturation"]
    sat = np.array([[0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s],
                    [0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s],
                    [0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s]], np.float32)
    x = np.clip(x @ sat.T, 0, 1)
    table = curve(np.linspace(0, 1, 65), v)
    x = np.interp(x, np.linspace(0, 1, 65), table)
    return np.round(x * 255).astype(np.uint8)
