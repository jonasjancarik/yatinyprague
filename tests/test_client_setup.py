"""Windows CUDA selection and model-download logs. No API keys, weights or GPU needed."""
import io
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
import paint_client as pc


class WindowsSetup(unittest.TestCase):
    def setUp(self):
        self.globals = pc.LANG, pc.PLAIN, pc.CONSOLE

    def tearDown(self):
        pc.LANG, pc.PLAIN, pc.CONSOLE = self.globals

    def test_cuda_source_is_explicit_and_only_selected_on_windows_x64(self):
        from packaging.markers import Marker
        source = Path(pc.__file__).read_text(encoding="utf-8")
        metadata = tomllib.loads("\n".join(line[2:] for line in source.split("# ///")[1].splitlines()[1:]))
        uv = metadata["tool"]["uv"]
        torch_source, = uv["sources"]["torch"]
        index, = uv["index"]
        self.assertEqual(torch_source["index"], index["name"])
        self.assertEqual(index["url"], "https://download.pytorch.org/whl/cu128")
        self.assertTrue(index["explicit"])
        marker = Marker(torch_source["marker"])
        self.assertTrue(marker.evaluate({"sys_platform": "win32", "platform_machine": "AMD64"}))
        for system, machine in (("darwin", "arm64"), ("linux", "x86_64"), ("win32", "ARM64")):
            self.assertFalse(marker.evaluate({"sys_platform": system, "platform_machine": machine}))

    def test_cpu_only_pytorch_is_distinguished_from_an_unusable_driver(self):
        import torch
        with mock.patch.object(pc.sys, "platform", "win32"), \
                mock.patch.object(torch.backends.mps, "is_available", return_value=False), \
                mock.patch.object(torch.cuda, "is_available", return_value=False):
            with mock.patch.object(torch.version, "cuda", None):
                self.assertIn("no CUDA support", pc.paint_shortfall())
            with mock.patch.object(torch.version, "cuda", "12.8"):
                self.assertIn("NVIDIA driver", pc.paint_shortfall())

    def test_cuda_kernel_is_checked_before_reporting_a_working_gpu(self):
        import torch
        with mock.patch.object(torch.backends.mps, "is_available", return_value=False), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch, "ones", side_effect=RuntimeError("no kernel image")):
            with self.assertRaisesRegex(SystemExit, "CUDA could not run a small test"):
                pc.pick_device()

    def test_gpu_failure_prevents_blender_and_model_downloads(self):
        srv = mock.Mock()
        srv.request.return_value.status_code = 200
        with mock.patch.object(sys, "argv", ["paint_client.py", "--lang", "en", "--server", "https://test.invalid",
                                             "--edition", "flux", "--blender", "download"]), \
                mock.patch.object(pc, "get_token", return_value="test"), \
                mock.patch.object(pc, "Server", return_value=srv), \
                mock.patch.object(pc, "offer_newsletter"), \
                mock.patch.object(pc, "choose_edition", return_value="flux"), \
                mock.patch.object(pc, "paint_shortfall", return_value="CUDA unavailable"), \
                tempfile.TemporaryDirectory() as run_dir, \
                mock.patch.object(pc, "RUN", pc.RunControl(Path(run_dir))), \
                mock.patch.object(pc, "download_blender") as blender, \
                mock.patch.object(pc, "load_pipeline") as model:
            with self.assertRaisesRegex(SystemExit, "CUDA unavailable"):
                pc.main()
            blender.assert_not_called()
            model.assert_not_called()
            pc.RUN.release()


class DownloadLogs(unittest.TestCase):
    def setUp(self):
        self.lang = pc.LANG
        pc.LANG = "en"

    def tearDown(self):
        pc.LANG = self.lang

    def test_reports_bytes_speed_elapsed_and_stalled_transfers_without_terminal_codes(self):
        from huggingface_hub.utils import disable_progress_bars, enable_progress_bars, are_progress_bars_disabled
        disabled = are_progress_bars_disabled()
        disable_progress_bars()
        try:
            with mock.patch.object(pc.time, "monotonic", return_value=100) as clock, \
                    mock.patch.object(pc, "log") as log, mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                progress = pc.ModelDownloadProgress("painting model")
                transfer = progress.tqdm_class(total=2**30, unit="B", desc="Downloading bytes")
                files = progress.tqdm_class(total=2**30, unit="B", desc="Reconstructing")
                clock.return_value = 110
                transfer.update(2**29)
                files.update(2**28)
                clock.return_value = 120
                progress.report()
                line = log.call_args.args[0]
                self.assertIn("received 0.50 GB", line)
                self.assertIn("files 0.25/1.00 GB", line)
                self.assertIn("25.6 MB/s", line)
                self.assertIn("elapsed 20 s", line)
                self.assertIn("last data 10 s ago", line)
                clock.return_value = 140
                progress.report()
                self.assertIn("0.0 MB/s", log.call_args.args[0])
                self.assertIn("last data 30 s ago", log.call_args.args[0])
                transfer.close()
                files.close()
                self.assertEqual(stderr.getvalue(), "")
        finally:
            if not disabled:
                enable_progress_bars()

    def test_failed_download_stops_heartbeat_and_does_not_claim_success(self):
        with mock.patch.object(pc, "log") as log:
            with self.assertRaisesRegex(OSError, "interrupted"):
                with pc.ModelDownloadProgress("painting model") as progress:
                    raise OSError("interrupted")
            self.assertFalse(progress.thread.is_alive())
            self.assertFalse(any("complete." in call.args[0] for call in log.call_args_list))

    def test_heartbeat_keeps_reporting_when_no_data_arrives(self):
        import threading
        reported = threading.Event()

        def record(line):
            if threading.current_thread().name == "model-download-progress":
                reported.set()

        with mock.patch.object(pc, "log", side_effect=record):
            with pc.ModelDownloadProgress("painting model", interval=0.01) as progress:
                self.assertTrue(reported.wait(2), "no heartbeat while waiting for data")
            self.assertFalse(progress.thread.is_alive())

    def test_plain_download_passes_byte_progress_callback_even_when_quiet(self):
        def snapshot(repo, **kwargs):
            bar = kwargs["tqdm_class"](total=2**29, unit="B", desc="Downloading bytes")
            bar.update(2**29)
            bar.close()
        with mock.patch.object(pc, "PLAIN", True), mock.patch.object(pc, "log") as log, \
                mock.patch("huggingface_hub.snapshot_download", side_effect=snapshot):
            pc.download_model(pc.MODEL, pc.MODEL_FILES, "painting model", quiet=True)
        self.assertTrue(any("received 0.50 GB" in c.args[0] for c in log.call_args_list))
        self.assertIn("complete", log.call_args.args[0])

    def test_interrupted_snapshot_is_not_mistaken_for_a_complete_model(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("huggingface_hub.snapshot_download", return_value=tmp):
            self.assertFalse(pc.model_downloaded())
            root = Path(tmp)
            for name in [*pc.MODEL_FILES, "pytorch_lora_weights.safetensors"]:
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"test")
            self.assertTrue(pc.model_downloaded())
            (root / "transformer/diffusion_pytorch_model.safetensors").unlink()
            self.assertFalse(pc.model_downloaded())


if __name__ == "__main__":
    unittest.main()
