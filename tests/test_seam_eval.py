"""Seam scores: how well neighbouring paintings join for a given fade width."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from seam_eval import pair_scores  # noqa: E402


def city(seed: int, size=1024) -> np.ndarray:
    """Blocky random 'buildings' with sharp edges, like a painting's outlines."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (size // 16, size // 16, 3)).astype(np.float32)
    return np.repeat(np.repeat(small, 16, axis=0), 16, axis=1)


class SeamScoreTests(unittest.TestCase):
    def test_paintings_that_agree_join_without_a_trace(self):
        a = city(1)
        b = np.zeros_like(a); b[:, :256] = a[:, 768:]  # b continues a exactly
        s = pair_scores(a, b, 256, [None, 64])
        self.assertLess(s["disagreement"], 1e-6)
        for f in (None, 64):
            self.assertAlmostEqual(s[f]["detail_kept"], 1, places=2)

    def test_whole_overlap_washes_out_more_detail_than_a_short_fade_and_a_cut_shows(self):
        a, b = city(1), city(2)  # two paintings that disagree everywhere in the overlap
        s = pair_scores(a, b, 256, [None, 64, 0])
        self.assertGreater(s["disagreement"], 0.2)
        self.assertLess(s[None]["detail_kept"], s[64]["detail_kept"])
        self.assertGreater(s[0]["step"], s[64]["step"])


if __name__ == "__main__":
    unittest.main()
