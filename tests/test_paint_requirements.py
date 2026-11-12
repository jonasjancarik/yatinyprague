import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client"))

try:
    import torch  # noqa: F401
    import paint_client as pc
except ImportError:  # the plain test run has no PyTorch; run with uv run --with torch ...
    pc = None


@unittest.skipIf(pc is None, "needs the painting client's packages")
class PaintRequirements(unittest.TestCase):
    def mac(self, gib):
        page = 16384
        return (mock.patch("torch.backends.mps.is_available", return_value=True),
                mock.patch.object(pc.os, "sysconf", side_effect=lambda k: page if k == "SC_PAGE_SIZE" else int(gib * 2**30 / page)),
                mock.patch.object(pc, "model_downloaded", return_value=True))

    def test_a_16_gb_mac_is_told_why_before_downloading(self):
        a, b, c = self.mac(16)
        with a, b, c:
            why = pc.paint_shortfall()
        self.assertIn("24 GB", why)
        self.assertIn("16", why)

    def test_a_24_gb_mac_can_paint(self):
        a, b, c = self.mac(24)
        with a, b, c:
            self.assertIsNone(pc.paint_shortfall())


if __name__ == "__main__":
    unittest.main()
