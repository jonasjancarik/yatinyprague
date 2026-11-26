"""A painter left running picks up a changed Blender render script with its next job."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
import paint_client as pc


class RenderScriptTests(unittest.TestCase):
    def test_each_job_uses_the_current_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            srv = mock.Mock()
            renderer = pc.Renderer(srv, None, ("blender", "4.2"), Path(tmp), 10)
            for n, body in enumerate([b"old camera", b"new camera"]):
                srv.request.return_value = mock.Mock(content=body)
                renderer.run({"job_id": f"j{n}", "sheets": [], "frames": []}, mock.Mock(), mock.Mock(), mock.Mock())
                self.assertEqual(renderer.script.read_bytes(), body)
            fetches = [c for c in srv.request.call_args_list if c.args == ("GET", "/api/asset/blender_render.py")]
            self.assertEqual(len(fetches), 2)
            self.assertFalse(renderer.script.with_suffix(".part").exists())


if __name__ == "__main__":
    unittest.main()
