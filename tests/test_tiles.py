"""The map's tile pyramid, for the main map's 1024 px paintings and the GPT version's 2048 px ones."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from tiles import MapTiles  # noqa: E402

COLOURS = {(0, 0): (200, 40, 40), (1, 0): (40, 200, 40), (0, 1): (40, 40, 200), (1, 1): (200, 200, 40)}


def build(scale: int):
    """A 2 x 2 map of flat-coloured paintings, painted at 1024 * scale px."""
    frames = [dict(id=f"h0_f{i}_{j}", i=i, j=j, status="accepted", r=n) for n, (i, j) in enumerate(COLOURS)]
    by_r = {f"/api/painting/{f['r']}": COLOURS[(f["i"], f["j"])] for f in frames}

    def fetch(path):
        buf = io.BytesIO()
        Image.new("RGB", (1024 * scale, 1024 * scale), by_r[path]).save(buf, "WEBP", lossless=True)
        return buf.getvalue()

    uploaded = {}
    tmp = tempfile.TemporaryDirectory()
    tiles = MapTiles(frames, fetch, lambda level, x, y, data: uploaded.__setitem__((level, x, y), data),
                     Path(tmp.name), "h0", scale=scale)
    tiles.update()
    tmp.cleanup()
    return tiles, {k: Image.open(io.BytesIO(v)) for k, v in uploaded.items()}


def pixel(im, x=None, y=None):
    a = np.asarray(im.convert("RGB"), int)
    return a[im.height // 2 if y is None else y, im.width // 2 if x is None else x]


def near(test, rgb, colour):  # tiles are lossy WebP
    test.assertLessEqual(int(np.abs(rgb - np.array(colour)).max()), 4, (rgb, colour))


class TileTests(unittest.TestCase):
    def test_main_map_has_one_tile_per_frame(self):
        tiles, up = build(1)
        self.assertEqual(tiles.top, 1)
        self.assertEqual(sorted(k[1:] for k in up if k[0] == 1), [(0, 0), (0, 1), (1, 0), (1, 1)])
        self.assertTrue(all(im.size == (768, 768) for (level, *_), im in up.items() if level == 1))
        near(self, pixel(up[(1, 1, 0)]), COLOURS[(1, 0)])

    def test_gpt_map_cuts_each_frame_into_four_tiles_and_adds_a_level(self):
        tiles, up = build(2)
        self.assertEqual(tiles.top, 2)
        self.assertEqual(tiles.level_size(2), (3072, 3072))
        top = {k[1:]: im for k, im in up.items() if k[0] == 2}
        self.assertEqual(len(top), 16)
        self.assertTrue(all(im.size == (768, 768) for im in top.values()))
        # frame (1, 0) owns tiles x 2-3, y 0-1; the corners where they meet are its middle
        near(self, pixel(top[(2, 0)], 767, 767), COLOURS[(1, 0)])
        near(self, pixel(top[(3, 1)], 0, 0), COLOURS[(1, 0)])
        # the level above has one tile per frame again, the whole map in one at level 0
        self.assertEqual(sorted(k[1:] for k in up if k[0] == 1), [(0, 0), (0, 1), (1, 0), (1, 1)])
        self.assertEqual(up[(0, 0, 0)].size, (768, 768))


if __name__ == "__main__":
    unittest.main()
