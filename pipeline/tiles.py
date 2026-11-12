"""Zoomable map tiles: the stitched map, cut into a pyramid the website can pan and zoom.

Each frame owns a block of the stitched map: its middle, blended with its neighbours over their
overlap exactly like export_map.py. On the main map a block is 768 px and the most detailed level
(`top`) has one 768 px tile per frame: tile (x, y) belongs to frame (i0 + x, j0 + y), where i0/j0
are the smallest frame indices the coordinator knows. The GPT version's paintings are twice as
large (scale 2), so its blocks are 1536 px, cut into 2 x 2 tiles of 768 px, and its map has one
more level. Each level above halves the scale, so level 0 is the whole city in one tile. Edge tiles at smaller levels are cut to the map's size (not padded), which
is what OpenSeadragon expects. Tiles at the most detailed level are lossless WebP (about 0.9 MB each);
the smaller levels are lossy, quality 88.

Before blending, each painting's water is evened out to one colour for its painter (water.py), so
the river doesn't change shade where frames meet; the evened paintings are cached next to the originals.
Then each painting's colour and tone are adjusted for its pipeline (tone.py, project.json "tone").

Each view (h0, h90, ...) has its own pyramid. Tiles are kept in <cache>/tiles/<view>/<level>/<x>_<y>.webp
(paintings, shared by all views, in <cache>/paintings) and uploaded to the coordinator. Adding frames
outside the current grid shifts i0/j0, so after that rebuild everything with `admin.py tiles`.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from camera import Camera
from tone import adjust, tone_for
from water import colour_for, even_water


def seam_weight(size: int, overlap: int, fade: int | None = None) -> np.ndarray:
    """Blend weight (size, size, 1) for a painting whose edges overlap its neighbours by `overlap` px.

    fade=None blends across the whole overlap with a linear ramp. A fade narrower than the overlap
    ("hemming") keeps each painting whole up to the middle of the overlap and crosses over within
    `fade` px there, so where two paintings disagree there is a short transition instead of a wide
    band in which both show at half strength. Either way a painting's weight and its neighbour's add
    up to 1 across the overlap, and no weight is quite 0, so a painting without a neighbour still
    shows to its edge. A corner's weight can be as small as 1e-8, so divide by the summed weights
    with a smaller floor than that.
    """
    t = np.arange(overlap, dtype=np.float32)
    if fade is None or fade >= overlap:
        r = (t + 1) / (overlap + 1)
    else:
        r = np.clip((t - (overlap - 1) / 2) / max(fade, 1) + 0.5, 0, 1)
    ramp = np.ones(size, np.float32)
    ramp[:overlap] = np.maximum(r, 1e-4)
    ramp[-overlap:] = ramp[:overlap][::-1]
    return (ramp[:, None] * ramp[None, :])[..., None]


class MapTiles:
    def __init__(self, frames: list[dict], fetch, upload, cache: Path, view: str, scale: int = 1,
                 fade: int | None = None, water: dict | None = None, tone: dict | None = None):
        """frames: one view's /api/frames rows; fetch(path) -> bytes; upload(level, x, y, webp bytes);
        cache: a folder for this coordinator's paintings and tiles; scale: paintings' size over frame_px;
        fade: seam fade in frame pixels (seam_weight), None for the whole overlap;
        water: water colours by pipeline (project.json "water", water.py), None to leave water as painted;
        tone: colour and tone adjustments by pipeline (project.json "tone", tone.py), None to leave them."""
        self.paintings, self.local = cache / "paintings", cache / "tiles" / view
        cam = Camera.load()
        self.k = scale
        self.F, self.T = cam.frame_px * scale, cam.step_px  # painting size; tile size
        self.B = cam.step_px * scale  # the block a frame owns
        self.margin = (self.F - self.B) // 2
        self.fetch, self.upload = fetch, upload
        self.i0, self.j0 = min(f["i"] for f in frames), min(f["j"] for f in frames)
        self.cols = max(f["i"] for f in frames) - self.i0 + 1
        self.rows = max(f["j"] for f in frames) - self.j0 + 1
        self.top = max(0, math.ceil(math.log2(max(self.cols, self.rows) * scale)))
        self.accepted = {(f["i"], f["j"]): f for f in frames if f["status"] == "accepted"}
        self.weight = seam_weight(self.F, self.F - self.B, fade and fade * scale)
        self.water = water or {}
        self.tone = tone or {}

    # ---------------------------------------------------------------- geometry
    def level_size(self, level: int) -> tuple[int, int]:
        """Map size in pixels at a level (rounded up, as OpenSeadragon does)."""
        k = 2 ** (self.top - level)
        return math.ceil(self.cols * self.B / k), math.ceil(self.rows * self.B / k)

    def tile_size(self, level: int, x: int, y: int) -> tuple[int, int]:
        w, h = self.level_size(level)
        return min(self.T, w - x * self.T), min(self.T, h - y * self.T)

    def path(self, level: int, x: int, y: int) -> Path:
        return self.local / str(level) / f"{x}_{y}.webp"

    # ---------------------------------------------------------------- building
    def painting(self, f: dict) -> np.ndarray:
        """A painting as the map shows it: water evened out, then colour and tone adjusted. Both start
        from the original painting, so changing either setting never adjusts an adjusted picture."""
        rgb = self.evened(f)
        if (t := tone_for(f.get("pipeline"), self.tone)) is not None:
            rgb = adjust(rgb, t)
        return rgb.astype(np.float32)

    def evened(self, f: dict) -> np.ndarray:
        p = self.paintings / f"{f['id']}_{f['r']}.webp"
        if not p.exists():
            self.paintings.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.fetch(f"/api/painting/{f['r']}"))
        colour = colour_for(f.get("pipeline"), self.water)
        if colour is not None:
            tag = hashlib.sha1(json.dumps([colour, self.F]).encode()).hexdigest()[:8]
            evened = self.paintings / f"{f['id']}_{f['r']}_water{tag}.webp"
            if evened.exists():
                return np.asarray(Image.open(evened).convert("RGB"))
        im = Image.open(p).convert("RGB")
        if im.size != (self.F, self.F):
            im = im.resize((self.F, self.F), Image.LANCZOS)
        rgb = np.asarray(im)
        if colour is not None:
            rgb = even_water(rgb, f["id"], colour)
            Image.fromarray(rgb).save(evened, "WEBP", lossless=True)
        return rgb

    def build_base(self, x: int, y: int) -> Image.Image | None:
        """The block frame (i0 + x, j0 + y) owns, before it is cut into tiles."""
        T, F, m = self.B, self.F, self.margin
        acc = np.zeros((T, T, 3), np.float32)
        wsum = np.zeros((T, T, 1), np.float32)
        i, j = self.i0 + x, self.j0 + y
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                f = self.accepted.get((i + di, j + dj))
                if not f:
                    continue
                # where this frame's painting sits relative to the block's top-left corner
                ox, oy = di * T - m, dj * T - m
                x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + F, T), min(oy + F, T)
                if x0 >= x1 or y0 >= y1:
                    continue
                img = self.painting(f)[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
                w = self.weight[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
                acc[y0:y1, x0:x1] += img * w
                wsum[y0:y1, x0:x1] += w
        if not wsum.any():
            return None
        rgb = np.clip(acc / np.maximum(wsum, 1e-12), 0, 255).astype(np.uint8)
        alpha = (wsum[..., 0] > 0).astype(np.uint8) * 255
        return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")

    def build_parent(self, level: int, x: int, y: int) -> Image.Image | None:
        out = Image.new("RGBA", self.tile_size(level, x, y))
        half, found = self.T // 2, False
        for dy in (0, 1):
            for dx in (0, 1):
                p = self.path(level + 1, 2 * x + dx, 2 * y + dy)
                if not p.exists():
                    continue
                child = Image.open(p)
                child = child.resize((math.ceil(child.width / 2), math.ceil(child.height / 2)), Image.LANCZOS)
                out.paste(child, (dx * half, dy * half))
                found = True
        return out if found else None

    def save(self, level: int, x: int, y: int, im: Image.Image) -> None:
        buf = io.BytesIO()
        if level == self.top:  # full detail: lossless, so zooming in shows the painting itself, not its compression
            im.save(buf, "WEBP", lossless=True, method=4)
        else:  # the smaller levels are scaled down, where lossy compression doesn't show
            im.save(buf, "WEBP", quality=88, method=5)
        p = self.path(level, x, y)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(buf.getvalue())
        self.upload(level, x, y, buf.getvalue())

    # ---------------------------------------------------------------- updating
    def update(self, frame_ids: set[tuple[int, int]] | None = None) -> int:
        """Rebuild the tiles touched by these frames (i, j), or every tile when None."""
        # a frame's edges spill 128 px into the eight tiles around its own
        dirty = set()
        for i, j in (self.accepted if frame_ids is None else frame_ids):
            dirty |= {(i - self.i0 + dx, j - self.j0 + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        dirty = {(x, y) for x, y in dirty if 0 <= x < self.cols and 0 <= y < self.rows}
        n, k, T = 0, self.k, self.T
        tiles = set()
        for x, y in sorted(dirty):
            if im := self.build_base(x, y):
                for dy in range(k):
                    for dx in range(k):
                        self.save(self.top, x * k + dx, y * k + dy, im.crop((dx * T, dy * T, dx * T + T, dy * T + T))); n += 1
            tiles |= {(x * k + dx, y * k + dy) for dx in range(k) for dy in range(k)}
        dirty = tiles
        for level in range(self.top - 1, -1, -1):
            dirty = {(x // 2, y // 2) for x, y in dirty}
            for x, y in sorted(dirty):
                if im := self.build_parent(level, x, y):
                    self.save(level, x, y, im); n += 1
        return n
