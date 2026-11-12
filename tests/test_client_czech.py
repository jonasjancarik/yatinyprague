import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client"))

try:
    import paint_client as pc
except ImportError:  # the plain test run may lack rich/requests; run with uv run --with rich --with requests ...
    pc = None

VIEWS = {"views": [{"id": "h0", "heading_deg": 0}], "elevation_deg": 30, "step_px": 1000, "px_per_m": 1.0,
         "centre": {"name": "Old Town Square", "xy": [0, 0]}}


@unittest.skipIf(pc is None, "needs the painting client's packages")
class Czech(unittest.TestCase):
    def setUp(self):
        self.places = pc.Places.__new__(pc.Places)
        self.places.info = VIEWS

    def tearDown(self):
        pc.LANG = "en"

    def test_places_and_numbers_read_naturally_in_czech(self):
        pc.LANG = "cs"
        self.assertEqual(self.places.describe("h0_f0_0"), "u Staroměstského náměstí, pohled na sever")
        self.assertEqual(self.places.describe("h0_f2_0"), "2,0 km východně od Staroměstského náměstí, pohled na sever")
        self.assertEqual(pc.num(20670), "20 670")
        self.assertEqual([pc.plural(n, "políčko", "políčka", "políček") for n in (1, 3, 5)],
                         ["políčko", "políčka", "políček"])

    def test_english_stays_as_it_was(self):
        self.assertEqual(self.places.describe("h0_f2_0"), "2.0 km east of Old Town Square, looking north")
        self.assertEqual(pc.num(20670), "20,670")

    def test_czech_answers_count_as_yes(self):
        self.assertTrue(pc.yes("ano") and pc.yes("A") and pc.yes("y"))
        self.assertFalse(pc.yes("n") or pc.yes(""))
        self.assertTrue(pc.yes("", default=True))



@unittest.skipIf(pc is None, "needs the painting client's packages")
class Plain(unittest.TestCase):
    def test_assistants_get_plain_lines(self):
        from unittest import mock
        quiet = {v: "" for v in (*pc.ASSISTANT_VARS, "YATINYPRAGUE_PLAIN")}
        with mock.patch.dict(pc.os.environ, quiet):
            self.assertFalse(pc.plain_wanted(False))
            self.assertTrue(pc.plain_wanted(True))
        with mock.patch.dict(pc.os.environ, {**quiet, "CODEX_SANDBOX": "seatbelt"}):
            self.assertTrue(pc.plain_wanted(False))


if __name__ == "__main__":
    unittest.main()
