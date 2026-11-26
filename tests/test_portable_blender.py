"""The client's own Blender download: checksum, unpacking, and remembering a "no". No network needed."""
import hashlib
import io
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
import paint_client as pc


def fake_tarball() -> bytes:
    """A stand-in for blender.org's Linux tarball: just the program, executable."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        data = b"#!/bin/sh\necho 'Blender 5.2.4'\n"
        info = tarfile.TarInfo("blender-5.2.4-linux-x64/blender")
        info.size, info.mode = len(data), 0o755
        t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def response(body: bytes):
    r = MagicMock()
    r.__enter__.return_value = r
    r.headers = {"content-length": str(len(body))}
    r.iter_content.return_value = [body[i:i + 1000] for i in range(0, len(body), 1000)]
    return r


class PortableBlenderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name)
        self.patches = [patch.object(pc, "CACHE", home / "cache"), patch.object(pc, "KEYS", home / "keys.json")]
        for p in self.patches:
            p.start()
        self.body = fake_tarball()
        self.build = ("blender-5.2.4-linux-x64.tar.xz", hashlib.sha256(self.body).hexdigest(), 1)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_download_checks_the_checksum_and_unpacks(self):
        with patch.object(pc, "portable_build", return_value=self.build), \
                patch.object(pc.requests, "get", return_value=response(self.body)):
            exe = pc.download_blender()
        self.assertEqual(exe, pc.portable_dir() / "blender-5.2.4-linux-x64/blender")
        if os.name != "nt":  # Windows does not expose POSIX executable permission bits
            self.assertTrue(exe.stat().st_mode & 0o100, "the program must stay executable")
        self.assertEqual(pc.portable_exe(), exe)
        self.assertFalse((pc.portable_dir() / self.build[0]).exists(), "the archive is deleted after unpacking")

    def test_a_tampered_download_is_refused(self):
        bad = (self.build[0], "0" * 64, 1)
        with patch.object(pc, "portable_build", return_value=bad), \
                patch.object(pc.requests, "get", return_value=response(self.body)):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                pc.download_blender()
        self.assertIsNone(pc.portable_exe())

    def test_a_half_unpacked_copy_is_not_used(self):
        exe = pc.portable_dir() / "blender-5.2.4-linux-x64/blender"
        exe.parent.mkdir(parents=True)
        exe.write_text("")
        self.assertIsNone(pc.portable_exe())  # no "ready" marker yet

    def test_no_is_remembered_but_render_only_still_asks(self):
        with patch.object(pc, "portable_build", return_value=self.build), \
                patch.object(pc.sys.stdin, "isatty", return_value=True), \
                patch.object(pc, "ask", return_value="n") as ask, \
                patch.object(pc, "download_blender") as download:
            self.assertIsNone(pc.offer_blender("auto"))
            self.assertIsNone(pc.offer_blender("auto"))
            self.assertEqual(ask.call_count, 1)
            self.assertIsNone(pc.offer_blender("only"))
            self.assertEqual(ask.call_count, 2)
            download.assert_not_called()

    def test_without_a_terminal_it_downloads(self):
        with patch.object(pc, "portable_build", return_value=self.build), \
                patch.object(pc.sys.stdin, "isatty", return_value=False), \
                patch.object(pc, "download_blender", return_value=Path("/x/blender")) as download, \
                patch.object(pc, "find_blender", return_value=("/x/blender", "5.2.4")):
            self.assertEqual(pc.offer_blender("auto"), ("/x/blender", "5.2.4"))
            download.assert_called_once()

    def test_no_build_for_this_computer(self):
        with patch.object(pc, "portable_build", return_value=None):
            self.assertIsNone(pc.offer_blender("auto"))


if __name__ == "__main__":
    unittest.main()
