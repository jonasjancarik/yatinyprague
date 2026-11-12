"""The map's tile pyramid, for the main map's 1024 px paintings and the GPT version's 2048 px ones."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from tiles import MapTiles, seam_weight  # noqa: E402

COLOURS = {(0, 0): (200, 40, 40), (1, 0): (40, 200, 40), (0, 1): (40, 40, 200), (1, 1): (200, 200, 40)}


def build(scale: int, fade: int | None = None):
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
                     Path(tmp.name), "h0", scale=scale, fade=fade)
    tiles.update()
    tmp.cleanup()
    tiles.uploaded = uploaded  # the WebP files as uploaded
    return tiles, {k: Image.open(io.BytesIO(v)) for k, v in uploaded.items()}


def pixel(im, x=None, y=None):
    a = np.asarray(im.convert("RGB"), int)
    return a[im.height // 2 if y is None else y, im.width // 2 if x is None else x]


def near(test, rgb, colour):  # the smaller levels are lossy WebP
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

    def test_only_the_most_detailed_level_is_lossless(self):
        # zooming all the way in should show the painting, not its compression; the smaller levels
        # are scaled down and stay lossy to keep them small
        for scale in (1, 2):
            tiles, _ = build(scale)
            for (level, *_), data in tiles.uploaded.items():
                lossless = data[12:16] == b"VP8L"  # the WebP chunk a lossless image starts with
                self.assertEqual(lossless, level == tiles.top, (scale, level))

    def test_short_fade_keeps_each_painting_whole_until_the_middle_of_the_overlap(self):
        # 40 px before the edge of frame (0, 0)'s block, the whole-overlap ramp already mixes in
        # frame (1, 0); a 64 px fade crosses over only within 32 px of the edge
        _, wide = build(1)
        _, hem = build(1, fade=64)
        self.assertGreater(int(np.abs(pixel(wide[(1, 0, 0)], 727) - np.array(COLOURS[(0, 0)])).max()), 20)
        near(self, pixel(hem[(1, 0, 0)], 727), COLOURS[(0, 0)])
        near(self, pixel(hem[(1, 1, 0)], 40), COLOURS[(1, 0)])


class SeamWeightTests(unittest.TestCase):
    def test_default_is_the_linear_ramp_across_the_whole_overlap(self):
        w = seam_weight(1024, 256)[512, :, 0]
        np.testing.assert_allclose(w[:256], np.arange(1, 257) / 257, rtol=1e-6)
        self.assertTrue(np.all(w[256:768] == 1))

    def test_neighbours_add_up_to_one_and_no_weight_is_zero(self):
        for fade in (None, 64, 32):
            w = seam_weight(1024, 256, fade)
            row = w[512, :, 0]
            np.testing.assert_allclose(row[768:] + row[:256], 1, atol=2e-4)
            # corners are the product of two edge weights; blending divides by their sum, so they
            # must stay above the floor it divides by (1e-12)
            self.assertGreater(float(w.min()), 1e-12)

    def test_fade_sets_how_wide_the_crossover_is(self):
        for fade in (64, 32):
            r = seam_weight(1024, 256, fade)[512, :256, 0]
            self.assertAlmostEqual(int(((r > 0.01) & (r < 0.99)).sum()), fade, delta=2)


if __name__ == "__main__":
    unittest.main()
