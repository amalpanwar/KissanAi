import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app import approved_cache_azure as azure
from app import approved_cache_blob as blob
from app import db


class FakeContainer:
    def __init__(self):
        self.data = {}
        self.closed = 0

    def upload_blob(self, name, data, overwrite=False):
        assert overwrite
        self.data[name] = data

    def download_blob(self, name, *, offset, length):
        assert offset == 0
        return SimpleNamespace(readall=lambda: self.data[name][:length])

    def list_blobs(self, *, name_starts_with, results_per_page):
        assert results_per_page == 100
        items = [SimpleNamespace(name=k, size=len(v)) for k, v in self.data.items()
                 if k.startswith(name_starts_with)]
        return SimpleNamespace(by_page=lambda: iter([items]))

    def close(self):
        self.closed += 1


class BlobCacheTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "KISAANAI_AZURE_APPROVED_CACHE": "1",
            "KISAANAI_AZURE_CACHE_BACKEND": "blob",
            "AZURE_APPROVED_CACHE_CONNECTION_STRING": "test-secret",
            "AZURE_APPROVED_CACHE_CONTAINER": "kisaan-approved-answers",
        }, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.clock = patch.object(azure, "before_cutoff", return_value=True)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        # The Blob module imports the shared cutoff function.
        self.blob_clock = patch.object(blob, "before_cutoff", return_value=True)
        self.blob_clock.start()
        self.addCleanup(self.blob_clock.stop)
        self.container = FakeContainer()
        self.client = patch.object(blob, "_container", return_value=self.container)
        self.client.start()
        self.addCleanup(self.client.stop)
        self.key = "a" * 64
        self.record = {"cache_key": self.key, "answer_text": "गेहूं की खेती"}

    def test_round_trip_and_listing_are_scoped(self):
        self.assertEqual(azure.configuration(), ("test-secret", "kisaan-approved-answers"))
        self.assertTrue(azure.put(self.record))
        self.container.data["other/private.json"] = b"{}"
        self.container.data["approved-v1/not-a-key.json"] = b"{}"
        self.assertEqual(azure.get(self.key), self.record)
        self.assertEqual(list(azure.records(azure.configuration())), [self.record])
        self.assertIn("approved-v1/" + self.key + ".json", self.container.data)

    def test_corrupt_and_oversized_blobs_are_not_returned(self):
        self.container.data["approved-v1/" + self.key + ".json"] = b"not-json"
        self.container.data["approved-v1/" + "b" * 64 + ".json"] = b"x" * (azure._MAX_BYTES + 1)
        self.assertIsNone(azure.get(self.key))
        self.assertEqual(list(azure.records(azure.configuration())), [])
        self.assertFalse(azure.put(dict(self.record, answer_text="x" * (azure._MAX_BYTES + 1))))

    def test_cutoff_and_invalid_configuration_do_not_contact_azure(self):
        with patch.object(azure, "before_cutoff", return_value=False), \
                patch.object(blob, "before_cutoff", return_value=False):
            self.assertIsNone(azure.configuration())
            self.assertIsNone(azure.get(self.key))
            self.assertFalse(azure.put(self.record))
        os.environ["AZURE_APPROVED_CACHE_CONTAINER"] = "Invalid_Name"
        self.assertIsNone(azure.configuration())
        os.environ["KISAANAI_AZURE_CACHE_BACKEND"] = "unknown"
        self.assertIsNone(azure.configuration())

    def test_table_remains_default(self):
        del os.environ["KISAANAI_AZURE_CACHE_BACKEND"]
        os.environ["AZURE_APPROVED_CACHE_TABLE"] = "KisaanApprovedAnswers"
        self.assertEqual(azure.configuration(), ("test-secret", "KisaanApprovedAnswers"))

    def test_feedback_writes_blob_and_restores_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.db"
            second = Path(tmp) / "second.db"
            db.init_db(first)
            qid = db.create_query_log(first, {
                "user_query": "How to grow wheat?", "composed_query": "How to grow wheat?",
                "topic": "crop_guide", "answer_text": "गेहूं की खेती", "references": ["guide"],
            })
            self.assertIsNotNone(db.save_feedback(first, {
                "query_log_id": qid, "rating": "correct", "english_source_chunks": [{"page": 135}],
            }))
            self.assertEqual(len(self.container.data), 1)
            db.init_db(second)
            answer = db.get_approved_feedback_answer(second, "How to grow wheat?")
            self.assertEqual(answer["answer"], "गेहूं की खेती")
            self.assertEqual(answer["english_source_chunks"], [{"page": 135}])

    def test_failed_blob_write_does_not_break_local_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.db"
            db.init_db(path)
            qid = db.create_query_log(path, {
                "user_query": "Wheat?", "composed_query": "Wheat?", "topic": "crop_guide",
                "answer_text": "गेहूं", "references": [],
            })
            with patch.object(self.container, "upload_blob", side_effect=RuntimeError("unavailable")):
                self.assertIsNotNone(db.save_feedback(path, {"query_log_id": qid, "rating": "correct"}))
            self.assertEqual(db.get_approved_feedback_answer(path, "Wheat?")["answer"], "गेहूं")


if __name__ == "__main__":
    unittest.main()
