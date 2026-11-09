"""Regression checks for publication retries. No server, credentials or GPU needed."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ["PIXEL_PRAHA_ADMIN_TOKEN"] = "test-only"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import admin


class PublicationTests(unittest.TestCase):
    def test_failed_publication_is_retried_without_new_submissions(self):
        pending = [{"frame_id": "f1_0", "result_id": 7}]
        calls = []
        fail_version = True

        def call(method, path, **kwargs):
            nonlocal fail_version
            calls.append(path)
            if path == "/admin/publications":
                return Mock(json=lambda: pending.copy())
            if path == "/admin/submitted":
                return Mock(json=lambda: [])
            if path == "/admin/tile-version" and fail_version:
                fail_version = False
                raise RuntimeError("injected upload failure")
            if path == "/admin/publications/ack":
                self.assertEqual(kwargs["json"], pending)
                pending.clear()
            return Mock()

        tiles = Mock()
        tiles.update.return_value = 4
        with patch.object(admin, "call", side_effect=call), patch.object(admin, "image"), \
                patch.object(admin, "upload_thumb"), patch.object(admin, "map_tiles", return_value=tiles):
            with self.assertRaisesRegex(RuntimeError, "injected upload failure"):
                admin.review_once()
            self.assertEqual(len(pending), 1)
            self.assertNotIn("/admin/publications/ack", calls)
            self.assertEqual(admin.review_once(), 0)
            self.assertEqual(pending, [])
            self.assertEqual(tiles.update.call_count, 2)
            tiles.update.assert_called_with({(1, 0)})

    def test_tile_failure_does_not_acknowledge(self):
        call = Mock(return_value=Mock(json=lambda: [{"frame_id": "f0_0", "result_id": 1}]))
        tiles = Mock()
        tiles.update.side_effect = RuntimeError("tile upload failed")
        with patch.object(admin, "call", call), patch.object(admin, "image"), \
                patch.object(admin, "upload_thumb"), patch.object(admin, "map_tiles", return_value=tiles):
            with self.assertRaisesRegex(RuntimeError, "tile upload failed"):
                admin.publish_pending()
        self.assertEqual([c.args[1] for c in call.call_args_list], ["/admin/publications"])

    def test_lost_ack_response_retries_the_completed_publication(self):
        pending = [{"frame_id": "f0_0", "result_id": 1}]
        attempts = 0

        def call(method, path, **kwargs):
            nonlocal attempts
            if path == "/admin/publications":
                return Mock(json=lambda: pending)
            if path == "/admin/publications/ack":
                attempts += 1
                if attempts == 1:
                    raise admin.requests.ConnectionError("response lost")
            return Mock()

        with patch.object(admin, "call", side_effect=call), patch.object(admin, "image"), \
                patch.object(admin, "upload_thumb"), patch.object(admin, "map_tiles"):
            with self.assertRaises(admin.requests.ConnectionError):
                admin.publish_pending()
            admin.publish_pending()
        self.assertEqual(attempts, 2)


if __name__ == "__main__":
    unittest.main()
