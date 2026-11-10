import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from checks import FRAME_PX, RENDER_PX, STEP_PX, judge_render  # noqa: E402


def city(seed=0, px=FRAME_PX + 3 * STEP_PX):
    """A made-up landscape large enough to cut a 3 x 3 grid of overlapping frames from."""
    noise = np.random.default_rng(seed).integers(0, 255, (px // 16, px // 16, 3), dtype=np.uint8)
    return Image.fromarray(noise).resize((px, px), Image.NEAREST).filter(ImageFilter.GaussianBlur(3))


def frame(im, i, j):
    """Frame (i, j) of the grid: neighbours overlap by FRAME_PX - STEP_PX, like the map's frames."""
    x, y = (i + 1) * STEP_PX, (j + 1) * STEP_PX
    crop = im.crop((x - STEP_PX, y - STEP_PX, x - STEP_PX + FRAME_PX, y - STEP_PX + FRAME_PX))
    return crop.resize((RENDER_PX, RENDER_PX), Image.LANCZOS)  # uploaded at Blender's full size


class RenderChecks(unittest.TestCase):
    def test_true_neighbours_are_accepted(self):
        im = city()
        verdict, s, _ = judge_render(frame(im, 0, 0), [(1, 0, frame(im, 1, 0)), (0, 1, frame(im, 0, 1)),
                                                       (-1, -1, frame(im, -1, -1))], [])
        self.assertEqual(verdict, "accepted")
        self.assertLess(s["overlap_diff"], 0.01)

    def test_a_render_of_another_place_is_rejected(self):
        im, elsewhere = city(), city(seed=1)
        self.assertEqual(judge_render(frame(elsewhere, 0, 0), [(1, 0, frame(im, 1, 0))], [])[0], "rejected")
        # the right place, but uploaded for the wrong frame (shifted by one step)
        self.assertEqual(judge_render(frame(im, 1, 0), [(1, 0, frame(im, 1, 0))], [])[0], "rejected")

    def test_without_neighbours_it_waits_or_needs_a_matching_second_render(self):
        im = city()
        r = frame(im, 0, 0)
        self.assertIsNone(judge_render(r, [], [])[0])
        self.assertEqual(judge_render(r, [], [r.copy()])[0], "accepted")
        self.assertIsNone(judge_render(r, [], [frame(city(seed=2), 0, 0)])[0])
        self.assertEqual(judge_render(r.resize((512, 512)), [], [])[0], "rejected")


if __name__ == "__main__":
    unittest.main()
