import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from tone import adjust, tone_for  # noqa: E402

SETTINGS = {"fastcello": {"warmth": -75, "brightness": 7, "contrast": 10, "shadows": -12, "midtones": 5,
                          "highlights": -5}}


class Tone(unittest.TestCase):
    def test_only_the_pipeline_it_is_set_for_is_adjusted(self):
        self.assertIsNotNone(tone_for("flux2-klein-4b-distilled+fastcello-flux2-klein-4b@4e747aa+hints", SETTINGS))
        self.assertIsNone(tone_for("flux2-klein-4b-distilled+mndf-pixel-flux2-klein-4b@4d7e3b8+hints", SETTINGS))
        self.assertIsNone(tone_for(None, SETTINGS))
        self.assertIsNone(tone_for("fastcello", {"fastcello": {"warmth": 0}}))

    def test_matches_the_comparison_page(self):
        # pixels of a FastCello painting, before and as the comparison page's SVG filter showed them
        before = np.array([[[240, 236, 217], [116, 48, 30], [155, 114, 87]]], np.uint8)
        page = np.array([[[221, 243, 251], [101, 40, 25], [140, 116, 102]]])
        after = adjust(before, SETTINGS["fastcello"]).astype(int)
        self.assertLessEqual(np.abs(after - page).max(), 3)

    def test_cooler_means_less_red_and_more_blue(self):
        grey = np.full((1, 1, 3), 128, np.uint8)
        r, g, b = adjust(grey, {"warmth": -75})[0, 0].astype(int)
        self.assertLess(r, 128)
        self.assertGreater(b, 128)


if __name__ == "__main__":
    unittest.main()
