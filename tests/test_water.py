"""Evening out the river: one water colour per painter, with bridges, boats and the banks left alone."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import water  # noqa: E402
from camera import Camera  # noqa: E402
from tiles import MapTiles  # noqa: E402

TARGET = [40.0, -15.0, -20.0]  # a blue-green


def river_on_left(i=0, j=0, z=186.0):
    """A made-up river covering the left 40% of frame h0_f{i}_{j}, as ground polygon at height z."""
    cam = Camera.load("h0")
    u0, v0, u1, v1 = cam.frame_rect(i, j, owned=False)
    um = u0 + 0.4 * (u1 - u0)
    pad = 100  # reach well past the frame's top and bottom
    return shapely.Polygon(cam.to_ground([(u0 - pad, v0 - pad), (um, v0 - pad), (um, v1 + pad), (u0 - pad, v1 + pad)], z)[:, :2])


def painting(size=1024):
    """Water on the left 40% in a shade that drifts from top to bottom, a grey bridge across it, and a
    blocky orange-and-white city on the right."""
    rng = np.random.default_rng(0)
    rgb = np.zeros((size, size, 3), np.float32)
    w = int(0.4 * size)
    drift = np.linspace(0, 1, size)[:, None, None]
    rgb[:, :w] = (1 - drift) * np.array([30, 110, 90]) + drift * np.array([20, 80, 120])
    rgb[:, :w] += rng.normal(0, 3, (size, w, 3))  # ripples
    rgb[size // 2 - 20:size // 2 + 20, :w] = (150, 150, 150)  # bridge
    blocks = rng.choice([[220, 110, 50], [235, 230, 220]], (size // 16, (size - w) // 16 + 1))
    rgb[:, w:] = np.repeat(np.repeat(blocks, 16, axis=0), 16, axis=1)[:size, :size - w]
    return np.clip(rgb, 0, 255).astype(np.uint8)


class WaterTests(unittest.TestCase):
    def setUp(self):
        self._areas = water._areas
        water._areas = river_on_left()

    def tearDown(self):
        water._areas = self._areas

    def test_lab_round_trip(self):
        rgb = np.random.default_rng(1).integers(0, 256, (64, 64, 3)).astype(np.uint8)
        self.assertLessEqual(int(np.abs(water.to_rgb(water.to_lab(rgb)).astype(int) - rgb).max()), 1)

    def test_water_takes_the_painters_colour_and_keeps_its_ripples(self):
        before = painting()
        after = water.even_water(before, "h0_f0_0", TARGET)
        lab = water.to_lab(after)
        for rows in (slice(50, 250), slice(800, 1000)):  # top and bottom of the drifting river
            np.testing.assert_allclose(np.median(lab[rows, 30:380], axis=(0, 1)), TARGET, atol=2)
        ripples = lambda a: np.diff(a[600:700, 30:380].astype(float), axis=1).std()
        self.assertGreater(ripples(after), 0.7 * ripples(before))

    def test_bridge_and_city_are_left_alone(self):
        before = painting()
        after = water.even_water(before, "h0_f0_0", TARGET)
        np.testing.assert_array_equal(after[505:519, 50:350], before[505:519, 50:350])  # bridge
        np.testing.assert_array_equal(after[:, 480:], before[:, 480:])  # city, past the river's edge

    def test_frame_without_water_is_left_as_painted(self):
        before = painting()
        self.assertIs(water.even_water(before, "h0_f9_9", TARGET), before)

    def test_colour_is_picked_by_the_painting_pipeline(self):
        colours = {"fastcello": [1, 2, 3], "gpt-image": [4, 5, 6]}
        self.assertEqual(water.colour_for("flux2-klein-4b-distilled+fastcello-flux2-klein-4b@4e747aa+hints", colours), [1, 2, 3])
        self.assertEqual(water.colour_for('gpt-image-2.6-sunburst {"quality": "low"}', colours), [4, 5, 6])
        self.assertIsNone(water.colour_for("flux2-klein-4b-distilled+mndf-pixel-flux2-klein-4b@4d7e3b8", colours))
        self.assertIsNone(water.colour_for(None, colours))

    def test_map_tiles_even_out_water_once_and_keep_the_result(self):
        frames = [dict(id="h0_f0_0", i=0, j=0, status="accepted", r=7, pipeline="x+fastcello+y")]
        buf = io.BytesIO()
        Image.fromarray(painting()).save(buf, "WEBP", lossless=True)
        fetched = []
        with tempfile.TemporaryDirectory() as tmp:
            tiles = MapTiles(frames, lambda p: fetched.append(p) or buf.getvalue(), lambda *a: None,
                             Path(tmp), "h0", water={"fastcello": TARGET})
            first = tiles.painting(frames[0])
            self.assertEqual(len(list((Path(tmp) / "paintings").glob("h0_f0_0_7_water*.webp"))), 1)
            np.testing.assert_array_equal(tiles.painting(frames[0]), first)
            self.assertEqual(len(fetched), 1)
            lab = water.to_lab(first[800:1000, 30:380].astype(np.uint8))
            np.testing.assert_allclose(np.median(lab, axis=(0, 1)), TARGET, atol=2)


if __name__ == "__main__":
    unittest.main()
