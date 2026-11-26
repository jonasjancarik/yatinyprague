"""One painter per computer, --status, --stop and its log file. No server, GPU or model needed."""
import io
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from rich.console import Console

CLIENT = Path(__file__).resolve().parents[1] / "client"
sys.path.insert(0, str(CLIENT))
import paint_client as pc

# A second painter process: takes the lock, then works "between frames" until asked to stop.
HOLDER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    import paint_client as pc
    pc.LANG = "en"
    pc.RUN = pc.RunControl(Path(sys.argv[2]))
    pc.RUN.acquire()
    print("ready", flush=True)
    for _ in range(300):
        if pc.RUN.stop_requested():
            break
        time.sleep(0.05)
""")


class RunControlTests(unittest.TestCase):
    def setUp(self):
        self.saved = pc.LANG, pc.RUN, pc.CONSOLE
        pc.LANG = "en"
        pc.CONSOLE = Console(file=io.StringIO(), force_terminal=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        pc.RUN.release()
        pc.LANG, pc.RUN, pc.CONSOLE = self.saved
        self.tmp.cleanup()

    def start_holder(self) -> subprocess.Popen:
        child = subprocess.Popen([sys.executable, "-c", HOLDER, str(CLIENT), str(self.dir)],
                                 stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.stdout.close)
        self.addCleanup(lambda: child.poll() is None and (child.kill(), child.wait()))
        self.assertEqual(child.stdout.readline().strip(), "ready")
        return child

    def test_a_second_painter_is_refused_and_can_stop_the_first(self):
        child = self.start_holder()
        other = pc.RunControl(self.dir)
        self.assertTrue(other.running())
        with self.assertRaisesRegex(SystemExit, f"already running on this computer \\(process {child.pid}\\)"):
            other.acquire()
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            other.show_status()
        self.assertIn(f"The painter is running (process {child.pid})", out.getvalue())
        self.assertIn("Now: starting", out.getvalue())
        with mock.patch("sys.stdout", io.StringIO()):
            other.request_stop()
        self.assertEqual(child.wait(10), 0)
        self.assertFalse(other.running(), "the lock goes when the painter stops")
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            other.show_status()
        self.assertIn("isn't running", out.getvalue())
        self.assertIn("Its last run:", out.getvalue())
        log = (self.dir / "painter.log").read_text(encoding="utf-8")
        self.assertIn("Stopping, as asked with --stop.", log)
        other.acquire()  # and the next run can start
        self.assertFalse(other.stop_requested(), "an old stop request doesn't stop the next run")
        other.release()  # Windows cannot remove the test directory while its lock file is open

    def test_the_lock_goes_even_when_the_painter_is_killed(self):
        child = self.start_holder()
        child.kill()
        child.wait(10)
        self.assertFalse(pc.RunControl(self.dir).running())

    def test_stop_without_a_painter_says_so(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            pc.RunControl(self.dir).request_stop()
        self.assertIn("isn't running", out.getvalue())
        self.assertFalse((self.dir / "painter.stop").exists())

    def test_log_file_gets_plain_lines(self):
        pc.RUN = pc.RunControl(self.dir)
        pc.RUN.acquire()
        pc.log("[ok]✓[/] Painted [place]Old Town[/]")
        text = (self.dir / "painter.log").read_text(encoding="utf-8")
        self.assertIn("✓ Painted Old Town", text)
        self.assertNotIn("[ok]", text)

    def session(self):
        srv = mock.Mock()
        return pc.Session(srv, "https://test.invalid", {}, "test GPU", mock.Mock()), srv

    def test_stop_is_answered_between_frames_and_while_waiting_for_work(self):
        pc.RUN = pc.RunControl(self.dir)
        pc.RUN.acquire()
        session, srv = self.session()
        (self.dir / "painter.stop").write_text("now")
        session.run(object(), None, 0, False, None, None)
        srv.request.assert_not_called()  # no new frame is claimed once a stop is asked for

        pc.RUN.stopping.clear()
        session.progress = mock.Mock()
        t = time.monotonic()
        session.wait()
        self.assertLess(time.monotonic() - t, 5, "waiting for work doesn't hold up a stop for a minute")

    def test_status_counts_frames_from_every_session(self):
        pc.RUN = pc.RunControl(self.dir)
        pc.RUN.acquire()
        main, _ = self.session()
        gpt, _ = self.session()
        gpt.gpt = mock.Mock()
        main.done, gpt.done, main.rendered = 2, 3, 1
        main.now("painting f1 (Old Town)")
        gpt.now("painting f2 of the GPT version (Petřín)")
        st = pc.RUN.read_status()
        self.assertEqual((st["painted"], st["rendered"]), (5, 1))
        self.assertEqual(st["doing"], ["painting f1 (Old Town)", "painting f2 of the GPT version (Petřín)"])


if __name__ == "__main__":
    unittest.main()
