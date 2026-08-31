from __future__ import annotations

import importlib.util
import http.client
import json
import socket
import struct
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().with_name("chad_meta_audit_viewer_v2.0.py")
SPEC = importlib.util.spec_from_file_location("chad_meta_audit_viewer", SCRIPT)
viewer = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(viewer)


class AuditRecordTests(unittest.TestCase):
    def valid_record(self) -> dict:
        return {
            "item_id": 4,
            "video_id": "1_068_1",
            "person_id": "4",
            "decision": "abnormal_subject",
            "ambiguity_reason": "",
            "attribute_hint": "path",
            "reviewer_id": "reviewer_a",
            "notes": "Direction reversal is visible.",
        }

    def test_validation_accepts_supported_decision(self):
        record = viewer.validate_audit_record(self.valid_record())
        self.assertEqual(record["decision"], "abnormal_subject")
        self.assertEqual(record["reviewer_id"], "reviewer_a")

    def test_reviewer_aliases_share_one_identity(self):
        self.assertEqual(
            viewer.reviewer_identity_key("reviewer-a"),
            viewer.reviewer_identity_key("reviewer_a"),
        )

    def test_validation_rejects_missing_reviewer(self):
        record = self.valid_record()
        record["reviewer_id"] = ""
        with self.assertRaisesRegex(ValueError, "reviewer"):
            viewer.validate_audit_record(record)

    def test_ambiguous_decision_requires_reason(self):
        record = self.valid_record()
        record["decision"] = "ambiguous"
        record["ambiguity_reason"] = ""
        with self.assertRaisesRegex(ValueError, "reason"):
            viewer.validate_audit_record(record)

    def test_records_preserve_independent_reviewers_and_people_and_export_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            records_path = Path(tmp) / viewer.AUDIT_RECORDS_FILE
            csv_path = Path(tmp) / viewer.AUDIT_RECORDS_CSV_FILE
            first = self.valid_record()
            second = {**first, "reviewer_id": "reviewer_b", "decision": "bystander"}
            third = {**first, "person_id": "5", "decision": "bystander"}

            viewer.persist_audit_record(records_path, csv_path, first)
            viewer.persist_audit_record(records_path, csv_path, second)
            viewer.persist_audit_record(records_path, csv_path, third)

            records = viewer.load_audit_records(records_path)
            self.assertEqual(len(records), 3)
            self.assertEqual({row["reviewer_id"] for row in records}, {"reviewer_a", "reviewer_b"})
            self.assertEqual({row["person_id"] for row in records}, {"4", "5"})
            csv_text = csv_path.read_text(encoding="utf-8")
            self.assertIn("abnormal_subject", csv_text)
            self.assertIn("bystander", csv_text)

    def test_persisting_reviewer_alias_replaces_same_historical_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            records_path = Path(tmp) / viewer.AUDIT_RECORDS_FILE
            csv_path = Path(tmp) / viewer.AUDIT_RECORDS_CSV_FILE
            first = {**self.valid_record(), "reviewer_id": "reviewer-a"}
            second = {**self.valid_record(), "reviewer_id": "reviewer_a", "decision": "bystander"}

            viewer.persist_audit_record(records_path, csv_path, first)
            viewer.persist_audit_record(records_path, csv_path, second)

            records = viewer.load_audit_records(records_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["reviewer_id"], "reviewer_a")
            self.assertEqual(records[0]["decision"], "bystander")

    def test_import_legacy_csv_adds_missing_records_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records_path = root / viewer.AUDIT_RECORDS_FILE
            csv_path = root / viewer.AUDIT_RECORDS_CSV_FILE
            legacy_path = root / "chad_audit_records.csv"
            legacy_path.write_text(
                "item_id,video_id,person_id,decision,ambiguity_reason,attribute_hint,reviewer_id,notes,updated_at\n"
                "4,1_068_1,4,abnormal_subject,,path,reviewer-a,,2026-08-05T11:34:15+00:00\n",
                encoding="utf-8",
            )

            self.assertEqual(
                viewer.import_legacy_audit_records(records_path, csv_path, legacy_path),
                1,
            )
            self.assertEqual(
                viewer.import_legacy_audit_records(records_path, csv_path, legacy_path),
                0,
            )
            records = viewer.load_audit_records(records_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["reviewer_id"], "reviewer-a")


class PayloadTests(unittest.TestCase):
    def test_payload_contains_gaps_trajectory_and_quality_statistics(self):
        keypoints = [[10.0 + i, 20.0 + i, 0.8] for i in range(17)]
        frames = {
            10: {"4": {"bbox": [10.0, 20.0, 20.0, 40.0], "kpts": keypoints}},
            12: {"4": {"bbox": [14.0, 20.0, 20.0, 40.0], "kpts": keypoints}},
        }
        labels = np.zeros(20, dtype=np.uint8)
        labels[11:13] = 1

        payload = viewer.make_item_payload("1_068_1", "4", frames, labels, pad=0, max_frames=20)

        self.assertEqual([row["frame"] for row in payload["frames"]], [10, 11, 12])
        self.assertEqual(payload["frames"][1]["persons"], {})
        self.assertAlmostEqual(payload["candidate_stats"]["observation_coverage"], 2 / 3)
        self.assertAlmostEqual(payload["candidate_stats"]["mean_keypoint_confidence"], 0.8)
        self.assertEqual(len(payload["trajectories"]["4"]), 2)
        self.assertEqual(payload["anomaly_intervals"], [[11, 12]])
        self.assertFalse(payload["video"]["matched"])

    def test_video_payload_uses_exact_filename_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "1_068_1.mp4"
            video_path.write_bytes(b"video-placeholder")
            self.assertEqual(viewer.match_video_file(root, "1_068_1"), video_path)
            self.assertIsNone(viewer.match_video_file(root, "1_068"))

            frames = {10: {"4": {"bbox": [10, 20, 20, 40], "kpts": [[10, 20, 0.8]] * 17}}}
            payload = viewer.make_item_payload(
                "1_068_1", "4", frames, np.zeros(20, dtype=np.uint8),
                pad=0, max_frames=20, video_path=video_path, video_fps=25,
            )
            self.assertTrue(payload["video"]["matched"])
            self.assertEqual(payload["video"]["filename"], "1_068_1.mp4")
            self.assertEqual(payload["video"]["fps"], 25.0)
            self.assertEqual(payload["video"]["url"], "/api/video?video_id=1_068_1")

    def test_selection_reserves_normal_controls_and_groups_videos(self):
        positives = [
            {"video_id": "2_001_1", "person_id": "2", "anomaly_overlap_ratio_observed": 0.9},
            {"video_id": "1_001_1", "person_id": "3", "anomaly_overlap_ratio_observed": 1.0},
            {"video_id": "1_001_1", "person_id": "1", "anomaly_overlap_ratio_observed": 0.8},
        ]
        controls = [
            {"video_id": "3_001_1", "person_id": "1", "anomaly_overlap_ratio_observed": 0.0},
            {"video_id": "1_001_1", "person_id": "9", "anomaly_overlap_ratio_observed": 0.0},
        ]

        selected = viewer.select_audit_rows(positives, controls, max_items=4)

        self.assertEqual(len(selected), 4)
        self.assertEqual(sum(row["anomaly_overlap_ratio_observed"] == 0 for row in selected), 2)
        self.assertEqual([row["video_id"] for row in selected], sorted(row["video_id"] for row in selected))


class AuditApiTests(unittest.TestCase):
    def test_api_saves_and_exports_reviewer_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / viewer.ENTRY_FILE).write_text("ok", encoding="utf-8")
            records_path = root / viewer.AUDIT_RECORDS_FILE
            csv_path = root / viewer.AUDIT_RECORDS_CSV_FILE
            handler = viewer.make_audit_handler(root, records_path, csv_path, threading.Lock())
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
                payload = {
                    "item_id": 1,
                    "video_id": "1_066_1",
                    "person_id": "3",
                    "decision": "bystander",
                    "ambiguity_reason": "",
                    "attribute_hint": "",
                    "reviewer_id": "reviewer_a",
                    "notes": "",
                }
                connection.request(
                    "POST",
                    "/api/records",
                    body=json.dumps(payload),
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                saved = json.loads(response.read())
                self.assertEqual(saved["decision"], "bystander")

                connection.request("GET", "/api/records")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(len(json.loads(response.read())), 1)

                connection.request("GET", "/api/export.csv")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn("bystander", response.read().decode("utf-8"))
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=2)

    def test_api_serves_matched_video_bytes_and_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "1_068_1.mp4"
            video_path.write_bytes(b"0123456789")
            handler = viewer.make_audit_handler(
                root,
                root / viewer.AUDIT_RECORDS_FILE,
                root / viewer.AUDIT_RECORDS_CSV_FILE,
                threading.Lock(),
                {"1_068_1": video_path},
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
                connection.request("GET", "/api/video?video_id=1_068_1", headers={"Range": "bytes=2-5"})
                response = connection.getresponse()
                self.assertEqual(response.status, 206)
                self.assertEqual(response.getheader("Content-Range"), "bytes 2-5/10")
                self.assertEqual(response.read(), b"2345")

                connection.request(
                    "GET",
                    "/api/video?video_id=1_068_1",
                    headers={"Range": "bytes=20-"},
                )
                response = connection.getresponse()
                self.assertEqual(response.status, 416)
                self.assertEqual(response.getheader("Content-Range"), "bytes */10")
                self.assertEqual(response.read(), b"")
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=2)

    def test_cancelled_invalid_range_request_keeps_server_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "1_068_1.mp4"
            video_path.write_bytes(b"0123456789")
            handler = viewer.make_audit_handler(
                root,
                root / viewer.AUDIT_RECORDS_FILE,
                root / viewer.AUDIT_RECORDS_CSV_FILE,
                threading.Lock(),
                {"1_068_1": video_path},
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                # Force a TCP reset after a request that produces 416. This
                # reproduces a browser abandoning a speculative seek request.
                connection = socket.create_connection(("127.0.0.1", server.server_port))
                connection.sendall(
                    b"GET /api/video?video_id=1_068_1 HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Range: bytes=20-\r\n"
                    b"Connection: close\r\n\r\n"
                )
                connection.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
                connection.close()
                time.sleep(0.05)

                healthy = http.client.HTTPConnection("127.0.0.1", server.server_port)
                healthy.request(
                    "GET", "/api/video?video_id=1_068_1", headers={"Range": "bytes=2-5"}
                )
                response = healthy.getresponse()
                self.assertEqual(response.status, 206)
                self.assertEqual(response.read(), b"2345")
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=2)


class HtmlTemplateTests(unittest.TestCase):
    def test_generated_page_contains_fullscreen_comparison_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "index.html"
            viewer.write_html(output, "index_v2.0.json")
            html = output.read_text(encoding="utf-8")

        self.assertIn('id="compare-open"', html)
        self.assertIn('id="compare-dialog"', html)
        self.assertIn('id="compare-video"', html)
        self.assertIn('id="compare-canvas"', html)
        self.assertIn('function openCompare()', html)
        self.assertIn('function syncFrameFromCompare()', html)

    def test_generated_page_limits_playback_to_label_window_and_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "index.html"
            viewer.write_html(output, "index_v2.0.json", post_label_tail_seconds=0.5)
            html = output.read_text(encoding="utf-8")

        self.assertIn('function labelWindow()', html)
        self.assertIn('requestVideoFrameCallback', html)
        self.assertIn('id="playback-rate"', html)
        self.assertIn('id="compare-playback-rate"', html)
        self.assertIn('id="skip-back"', html)
        self.assertIn('id="compare-skip-forward"', html)
        self.assertIn('function labelFrameIndexAtMediaTime(time)', html)
        self.assertIn('sourceFrame<first-.5||sourceFrame>last+.5', html)
        self.assertNotIn('Math.abs(candidate-sourceFrame)<=.55', html)
        self.assertIn('function auditPlaybackWindow(video)', html)
        self.assertIn('function clipAuditTime(time,video)', html)
        self.assertIn('label.end+safeTail', html)
        self.assertIn('mainPlaybackCapped=true', html)
        self.assertIn('function handleMainVideoEnded()', html)
        self.assertIn('const DEFAULT_POST_LABEL_TAIL_SECONDS=0.5;', html)
        self.assertIn("withVideo&&mainOverlayFrameIdx===null?'':", html)
        self.assertIn("hasLabel?`第 ${frame.frame} 帧 · ${frameIdx+1}/${current.frames.length}`:''", html)
        self.assertNotIn('当前视频帧无可用标签', html)
        self.assertNotIn('当前视频帧无标签', html)
        self.assertIn('mediaTime>=window.end-window.frameDuration*.25', html)
        self.assertNotIn('draw();},120)', html)


if __name__ == "__main__":
    unittest.main()
