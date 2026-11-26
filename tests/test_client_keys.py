"""Keeping the painter's key out of ordinary logs: --show-key prints it only when asked. No server needed."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CLIENT = Path(__file__).resolve().parents[1] / "client"
sys.path.insert(0, str(CLIENT))
import paint_client as pc


class KeyTests(unittest.TestCase):
    def setUp(self):
        self.saved = pc.LANG, pc.KEYS
        pc.LANG = "en"
        self.tmp = tempfile.TemporaryDirectory()
        pc.KEYS = Path(self.tmp.name) / "keys.json"

    def tearDown(self):
        pc.LANG, pc.KEYS = self.saved
        self.tmp.cleanup()

    def test_signing_up_keeps_the_key_out_of_the_log(self):
        a = mock.Mock(token=None, forget_key=False, name="Test Painter")
        a.name = "Test Painter"
        reply = mock.Mock(status_code=200)
        reply.json.return_value = {"name": "Test Painter", "token": "secret-key-123"}
        with mock.patch.object(pc, "Server") as server, mock.patch.object(pc, "log") as log:
            server.return_value.request.return_value = reply
            self.assertEqual(pc.get_token("https://test.invalid", a), "secret-key-123")
        lines = " ".join(c.args[0] for c in log.call_args_list)
        self.assertNotIn("secret-key-123", lines)
        self.assertIn("--show-key", lines)

    def test_show_key_prints_the_saved_key_only_when_asked(self):
        pc.save_key("https://test.invalid", "Test Painter", "secret-key-123")
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            pc.show_key("https://test.invalid")
        self.assertIn("secret-key-123", out.getvalue())
        self.assertIn("YATINYPRAGUE_TOKEN", out.getvalue())
        with self.assertRaisesRegex(SystemExit, "no saved key"):
            pc.show_key("https://other.invalid")


if __name__ == "__main__":
    unittest.main()
