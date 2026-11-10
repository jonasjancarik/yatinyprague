"""Regression checks for publication retries. No server, credentials or GPU needed."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ["YATINYPRAGUE_ADMIN_TOKEN"] = "test-only"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import admin


class PublicationTests(unittest.TestCase):
    def test_failed_publication_is_retried_without_new_submissions(self):
        pending = [{"frame_id": "h70_f1_0", "result_id": 7}]
        calls = []
        fail_version = True

        def call(method, path, **kwargs):
            nonlocal fail_version
            calls.append(path)
            if path == "/admin/publications":
                return Mock(json=lambda: pending.copy())
            if path in ("/admin/submitted", "/admin/renders"):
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

    def test_each_view_updates_its_own_tiles(self):
        pending = [{"frame_id": "h70_f1_0", "result_id": 1}, {"frame_id": "h250_f-2_3", "result_id": 2},
                   {"frame_id": "h70_f1_1", "result_id": 3}]
        call = Mock(return_value=Mock(json=lambda: pending))
        made = {}

        def map_tiles(view, edition="flux"):
            made[view] = Mock(update=Mock(return_value=1))
            return made[view]
        with patch.object(admin, "call", call), patch.object(admin, "image"), \
                patch.object(admin, "upload_thumb"), patch.object(admin, "map_tiles", side_effect=map_tiles):
            admin.publish_pending()
        self.assertEqual(sorted(made), ["h250", "h70"])
        made["h70"].update.assert_called_once_with({(1, 0), (1, 1)})
        made["h250"].update.assert_called_once_with({(-2, 3)})

    def test_gpt_paintings_go_to_their_own_map(self):
        pending = [{"edition": "flux", "frame_id": "h70_f1_0", "result_id": 1},
                   {"edition": "gpt", "frame_id": "h70_f1_0", "result_id": 2}]
        call = Mock(return_value=Mock(json=lambda: pending))
        made = {}

        def map_tiles(view, edition="flux"):
            made[(edition, view)] = Mock(update=Mock(return_value=1))
            return made[(edition, view)]
        with patch.object(admin, "call", call), patch.object(admin, "image"), \
                patch.object(admin, "upload_thumb") as thumb, patch.object(admin, "map_tiles", side_effect=map_tiles):
            admin.publish_pending()
        self.assertEqual(sorted(made), [("flux", "h70"), ("gpt", "h70")])
        self.assertEqual([c.args[2] for c in thumb.call_args_list], ["flux", "gpt"])
        call.assert_any_call("POST", "/admin/publications/ack", json=pending)

    def test_tile_failure_does_not_acknowledge(self):
        call = Mock(return_value=Mock(json=lambda: [{"frame_id": "h70_f0_0", "result_id": 1}]))
        tiles = Mock()
        tiles.update.side_effect = RuntimeError("tile upload failed")
        with patch.object(admin, "call", call), patch.object(admin, "image"), \
                patch.object(admin, "upload_thumb"), patch.object(admin, "map_tiles", return_value=tiles):
            with self.assertRaisesRegex(RuntimeError, "tile upload failed"):
                admin.publish_pending()
        self.assertEqual([c.args[1] for c in call.call_args_list], ["/admin/publications"])

    def test_lost_ack_response_retries_the_completed_publication(self):
        pending = [{"frame_id": "h70_f0_0", "result_id": 1}]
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
