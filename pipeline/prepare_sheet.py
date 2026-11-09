"""Unpack an IPR mesh sheet ZIP into data/sheets/<name>/ ready for rendering.

uv run pipeline/prepare_sheet.py ~/Downloads/ML-57-14.zip [--keep-zip]

- OBJ and MTL files are extracted as they are.
- Textures (9005 px, ~5 cm/px) are shrunk to 2048 px. The map is drawn at
  3.4 px/m, so that is still finer than the render needs, and it keeps Blender's
  memory use around 400 MB per sheet instead of ~8 GB.
- tiles.json records each tile's ground outline so renders load only the tiles
  they can see.
"""
from __future__ import annotations

import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from camera import ROOT  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
TEXTURE_PX = 2048


def obj_bounds(data: bytes):
    xyz = np.array(re.findall(rb"^v (\S+) (\S+) (\S+)", data, flags=re.M), dtype=float)
    return xyz.min(0).tolist(), xyz.max(0).tolist()


def main(zip_path: str) -> None:
    name = re.search(r"ML-(\d+-\d+)", Path(zip_path).name).group(1)
    out = ROOT / "data" / "sheets" / name
    out.mkdir(parents=True, exist_ok=True)
    tiles = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            fn = Path(info.filename).name
            if not fn:
                continue
            data = z.read(info)
            if fn.endswith(".jpg"):
                im = Image.open(io.BytesIO(data))
                im.thumbnail((TEXTURE_PX, TEXTURE_PX), Image.LANCZOS)
                im.save(out / fn, quality=90)
            else:
                (out / fn).write_bytes(data)
                if fn.endswith(".obj"):
                    lo, hi = obj_bounds(data)
                    tiles[fn] = dict(min=lo, max=hi)
    (out / "tiles.json").write_text(json.dumps(tiles, indent=1))
    print(f"sheet {name}: {len(tiles)} tiles -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
