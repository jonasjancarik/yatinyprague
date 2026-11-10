"""How built-up a frame is decides when it's painted: the city first, forests and fields last."""
import sys
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from builtup import built_share, tier  # noqa: E402
from plan import BUILT_TIERS, TIER_GAP  # noqa: E402


class BuiltUpTests(unittest.TestCase):
    def test_share_counts_buildings_whose_centre_is_inside(self):
        # rows: x, y, area in m²; a 100 x 100 m frame holds two buildings, a third is outside
        b = np.array([[10, 10, 1500], [50, 50, 500], [500, 500, 9000]], np.float64)
        self.assertAlmostEqual(built_share([box(0, 0, 100, 100), box(1000, 1000, 1100, 1100)], b)[0], 0.2)
        self.assertEqual(built_share([box(1000, 1000, 1100, 1100)], b), [0.0])

    def test_tiers_put_the_city_first_and_forests_last(self):
        self.assertEqual([tier(s, BUILT_TIERS) for s in (0.5, 0.10, 0.05, 0.03, 0.01, 0.0)], [0, 0, 1, 1, 2, 2])

    def test_a_far_built_up_frame_comes_before_a_near_forest(self):
        far_city = -9_000 - tier(0.3, BUILT_TIERS) * TIER_GAP
        near_forest = -500 - tier(0.0, BUILT_TIERS) * TIER_GAP
        self.assertGreater(far_city, near_forest)


if __name__ == "__main__":
    unittest.main()
