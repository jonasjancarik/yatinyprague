"""Print check scores for honest paintings and for typical fakes, to set thresholds.

uv run pipeline/calibrate_checks.py RENDER_DIR PAINT_DIR [OTHER_PAINT_DIR]

RENDER_DIR and PAINT_DIR hold matching file stems (render X.png/jpg, painting X.png).
OTHER_PAINT_DIR (optional) holds a second honest painting of the same frames,
e.g. from another seed or step count, for the spot-check numbers.
"""
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from checks import match, scores  # noqa: E402


def find(d: Path, stem: str) -> Path:
    return next(p for p in d.iterdir() if p.stem == stem)


rd, pd = Path(sys.argv[1]), Path(sys.argv[2])
od = Path(sys.argv[3]) if len(sys.argv) > 3 else None
stems = sorted(p.stem for p in pd.iterdir() if p.suffix in (".png", ".jpg", ".webp"))
for k, s in enumerate(stems):
    r = Image.open(find(rd, s)).convert("RGB")
    p = Image.open(find(pd, s)).convert("RGB")
    other = Image.open(find(pd, stems[(k + 1) % len(stems)])).convert("RGB")
    cases = {
        "honest painting": p,
        "render sent back": r,
        "render, saturated+posterized": ImageOps.posterize(ImageEnhance.Color(r).enhance(1.8), 4),
        "render, cartoon filter": ImageEnhance.Color(r.filter(ImageFilter.ModeFilter(5))).enhance(2.0),
        "painting of another frame": other,
        "painting shifted 40 px": p.transform(p.size, Image.AFFINE, (1, 0, 40, 0, 1, 0)),
        "flipped painting": ImageOps.mirror(p),
        "plain grey": Image.new("RGB", p.size, (128, 128, 128)),
    }
    print(f"== {s}")
    for name, im in cases.items():
        print(f"  {name:32s} {scores(r, im)}")
    if od and any(q.stem == s for q in od.iterdir()):
        print(f"  {'match: other honest painting':32s} {match(p, Image.open(find(od, s)))}")
    print(f"  {'match: painting of another frame':32s} {match(p, other)}")
