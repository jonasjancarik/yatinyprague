"""The painting client's prompt embeddings: a copy kept from an older painting setup is replaced."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client"))
try:
    from safetensors.numpy import save
    import paint_client as pc
except ImportError:  # the client's own dependencies aren't in the project's environment
    pc = None


def embeds(pipeline: str) -> bytes:
    return save({"prompt_embeds": np.zeros((2, 3), np.float32)}, metadata={"pipeline": pipeline})


class FakeServer:
    def __init__(self, body: bytes):
        self.body, self.calls = body, 0

    def request(self, method, path):
        self.calls += 1
        return mock.Mock(content=self.body, raise_for_status=lambda: None)


@unittest.skipIf(pc is None, "needs the painting client's dependencies (uv run --with safetensors ...)")
class EmbedsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(pc, "CACHE", Path(self.tmp.name))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_kept_copy_for_this_setup_is_used_without_downloading(self):
        (Path(self.tmp.name) / pc.EMBEDS).write_bytes(embeds(pc.PIPELINE))
        srv = FakeServer(b"")
        pc.plain_embeds(srv)
        self.assertEqual(srv.calls, 0)

    def test_copy_from_an_older_setup_is_downloaded_again(self):
        (Path(self.tmp.name) / pc.EMBEDS).write_bytes(embeds("flux2-klein-4b-distilled+mndf-pixel+hints"))
        srv = FakeServer(embeds(pc.PIPELINE))
        path = pc.plain_embeds(srv)
        self.assertEqual(srv.calls, 1)
        self.assertEqual(pc.embeds_pipeline(path), pc.PIPELINE)

    def test_server_embeds_for_another_setup_are_refused(self):
        srv = FakeServer(embeds("something-else"))
        with self.assertRaises(SystemExit):
            pc.plain_embeds(srv)
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
