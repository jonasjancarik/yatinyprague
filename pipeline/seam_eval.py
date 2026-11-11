"""How well neighbouring paintings join: scores and pictures for a folder of paintings.

uv run pipeline/seam_eval.py out/some-paintings [--fades none,64,32] [--out out/seams/some-paintings]

The folder holds paintings named by frame id (h0_f1_0.png, .webp or .jpg), any number of views,
at 1024 px or the GPT version's 2048 px. For every pair of neighbours it measures, in their overlap:

- disagreement: how different the two paintings are (mean absolute difference, 0-1). Two
  paintings of the same ground never match exactly; the lower, the easier the seam is to hide.
- colour: the same after blurring away detail, so only differences in colour and light are
  left. These are what a narrow fade can turn into a visible line.

and for each fade width (tiles.seam_weight; "none" is the whole overlap, as the map uses now):

- detail kept: the blended overlap's edge strength over the two paintings' own. Below 1, the
  blend has washed out detail or drawn things twice, half-transparent.
- step: how much the picture changes across the middle of the seam, over how much each painting
  changes there on its own, at the scale (1, 4 or 16 px) where that is largest. Well above 1,
  the seam shows as a line.

It writes each view's stitched block for every fade, and close-ups of the worst seams, to --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
from camera import ROOT, Camera, parse_frame_id  # noqa: E402
from tiles import seam_weight  # noqa: E402

SUFFIXES = (".png", ".webp", ".jpg", ".jpeg")


def load(folder: Path) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """view -> {(i, j): painting as float RGB 0-255}, all at the size of the first one."""
    views: dict[str, dict] = {}
    size = None
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in SUFFIXES or "_f" not in p.stem:
            continue
        try:
            view, i, j = parse_frame_id(p.stem)
        except ValueError:
            continue
        im = Image.open(p).convert("RGB")
        size = size or im.size[0]
        if im.size != (size, size):
            im = im.resize((size, size), Image.LANCZOS)
        views.setdefault(view, {})[(i, j)] = np.asarray(im, np.float32)
    return views


def _grad(a: np.ndarray) -> np.ndarray:
    g = a.mean(axis=-1)
    return np.abs(np.diff(g, axis=1))[:-1] + np.abs(np.diff(g, axis=0))[:, :-1]


def _blur(a: np.ndarray, px: int) -> np.ndarray:
    return np.asarray(Image.fromarray(a.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(px)), np.float32)


def blend_pair(a: np.ndarray, b: np.ndarray, overlap: int, fade: int | None) -> np.ndarray:
    """The overlap of a (left) and b (right), blended as the map would, across its width."""
    w = seam_weight(a.shape[0], overlap, fade)[0, :, 0]  # one row; y doesn't matter for a pair
    wa, wb = w[-overlap:], w[:overlap]
    return (a[:, -overlap:] * wa[None, :, None] + b[:, :overlap] * wb[None, :, None]) / (wa + wb)[None, :, None]


def pair_scores(a: np.ndarray, b: np.ndarray, overlap: int, fades: list[int | None]) -> dict:
    """a and b side by side (b to the right of a); for a vertical pair pass both transposed."""
    oa, ob = a[:, -overlap:], b[:, :overlap]
    k = a.shape[0] // 1024 or 1
    out = {"disagreement": float(np.abs(oa - ob).mean() / 255),
           "colour": float(np.abs(_blur(oa, 16 * k) - _blur(ob, 16 * k)).mean() / 255)}
    own = (_grad(oa).mean() + _grad(ob).mean()) / 2
    mid = overlap // 2
    alone_lo = {r: [_blur(x, r).mean(axis=-1) if r > 1 else x.mean(axis=-1) for x in (oa, ob)] for r in (1, 4 * k, 16 * k)}
    for fade in fades:
        bl = blend_pair(a, b, overlap, fade)
        steps = []
        for r, alone in alone_lo.items():
            # change across the seam's middle at this scale, against the same in each painting alone
            lo = _blur(bl, r).mean(axis=-1) if r > 1 else bl.mean(axis=-1)
            d = lambda im: np.abs(im[:, mid + r] - im[:, mid - r]).mean()
            steps.append(d(lo) / max(np.mean([d(x) for x in alone]), 1e-6))
        out[fade] = {"detail_kept": float(_grad(bl).mean() / own), "step": float(max(steps))}
    return out


def stitch(frames: dict[tuple[int, int], np.ndarray], step: int, fade: int | None) -> np.ndarray:
    size = next(iter(frames.values())).shape[0]
    i0, j0 = min(i for i, _ in frames), min(j for _, j in frames)
    W = (max(i for i, _ in frames) - i0) * step + size
    H = (max(j for _, j in frames) - j0) * step + size
    acc = np.zeros((H, W, 3), np.float32)
    ws = np.zeros((H, W, 1), np.float32)
    w = seam_weight(size, size - step, fade)
    for (i, j), im in frames.items():
        y, x = (j - j0) * step, (i - i0) * step
        acc[y:y + size, x:x + size] += im * w
        ws[y:y + size, x:x + size] += w
    rgb = np.clip(acc / np.maximum(ws, 1e-12), 0, 255).astype(np.uint8)
    rgb[ws[..., 0] == 0] = 255  # missing frames: white
    return rgb


def name(fade: int | None) -> str:
    return "whole overlap" if fade is None else f"{fade} px fade"


def evaluate(folder: Path, out: Path, fades: list[int | None]) -> dict:
    cam = Camera.load()
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for view, frames in load(folder).items():
        size = next(iter(frames.values())).shape[0]
        k = size // cam.frame_px
        step, overlap = cam.step_px * k, (cam.frame_px - cam.step_px) * k
        sfades = [f and f * k for f in fades]  # fades are in frame pixels, like the map's setting
        pairs = []
        for (i, j), a in frames.items():
            if (b := frames.get((i + 1, j))) is not None:
                pairs.append(((i, j), (i + 1, j), pair_scores(a, b, overlap, sfades)))
            if (b := frames.get((i, j + 1))) is not None:
                at, bt = a.transpose(1, 0, 2), b.transpose(1, 0, 2)
                pairs.append(((i, j), (i, j + 1), pair_scores(at, bt, overlap, sfades)))
        if not pairs:
            continue
        stitched = {f: stitch(frames, step, sf) for f, sf in zip(fades, sfades)}
        for f, im in stitched.items():
            Image.fromarray(im).save(out / f"{view}_{'whole' if f is None else f'fade{f}'}.jpg", quality=92)
        i0, j0 = min(i for i, _ in frames), min(j for _, j in frames)
        # close-ups of the two seams where the paintings disagree most, at 1024 px scale
        for n, (p, q, s) in enumerate(sorted(pairs, key=lambda t: -t[2]["disagreement"])[:2]):
            vert = p[0] != q[0]  # neighbours side by side: the seam runs down
            x = (q[0] - i0) * step + overlap // 2 if vert else (p[0] - i0) * step + size // 2
            y = (p[1] - j0) * step + size // 2 if vert else (q[1] - j0) * step + overlap // 2
            h = 120 * k
            crops = [Image.fromarray(stitched[f][y - h:y + h, x - h:x + h]).resize((480, 480), Image.LANCZOS) for f in fades]
            sheet = Image.new("RGB", (490 * len(fades), 510), "white")
            dr = ImageDraw.Draw(sheet)
            for m, (c, f) in enumerate(zip(crops, fades)):
                sheet.paste(c, (m * 490, 30))
                dr.text((m * 490 + 4, 8), name(f), fill="black")
            sheet.save(out / f"{view}_seam{n}.jpg", quality=92)
        report[view] = {
            "frames": len(frames), "pairs": len(pairs),
            "disagreement": float(np.mean([s["disagreement"] for *_, s in pairs])),
            "colour": float(np.mean([s["colour"] for *_, s in pairs])),
            **{name(f): {m: float(np.mean([s[sf][m] for *_, s in pairs])) for m in ("detail_kept", "step")}
               for f, sf in zip(fades, sfades)},
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--fades", default="none,64,32", help="fade widths in frame pixels; none = whole overlap")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    fades = [None if f == "none" else int(f) for f in a.fades.split(",")]
    out = a.out or ROOT / "out" / "seams" / a.folder.name
    report = evaluate(a.folder, out, fades)
    if not report:
        sys.exit("no neighbouring paintings in that folder")
    for view, r in report.items():
        print(f"{view}: {r['frames']} frames, {r['pairs']} seams, disagreement {r['disagreement']:.3f}, colour {r['colour']:.3f}")
        for f in fades:
            s = r[name(f)]
            print(f"  {name(f):>14}: detail kept {s['detail_kept']:.2f}, step {s['step']:.2f}")
    print(f"pictures in {out}")


if __name__ == "__main__":
    main()
