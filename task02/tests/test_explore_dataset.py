from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from explore_dataset import audit_dataset


class DatasetAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.dataset = self.root / "dataset"
        self._make_pdf(self.dataset / "NCERT_RAG_DATA/Class_11/Biology/The Living World.pdf", 2)
        self._make_pdf(self.dataset / "NCERT_RAG_DATA/Class_12/Biology/Sexual Reproduction.pdf", 1)
        manifest = {
            "corpus_version": "ncert-bio-v1",
            "documents": [
                {"document_id": "kebo101", "class": 11, "chapter_number": 1, "subject": "Biology", "relative_path": "NCERT_RAG_DATA/Class_11/Biology/The Living World.pdf", "physical_page_count": 2},
                {"document_id": "lebo101", "class": 12, "chapter_number": 1, "subject": "Biology", "relative_path": "NCERT_RAG_DATA/Class_12/Biology/Sexual Reproduction.pdf", "physical_page_count": 1},
            ],
        }
        (self.data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.pages = self.data / "pages.jsonl"
        self.valid_entries = [
            {"page_id": "ncert-bio-v1-C11-BIO-CH01-kebo101-P0001", "document_id": "kebo101", "physical_page_number": 1},
            {"page_id": "ncert-bio-v1-C11-BIO-CH01-kebo101-P0002", "document_id": "kebo101", "physical_page_number": 2},
            {"page_id": "ncert-bio-v1-C12-BIO-CH01-lebo101-P0001", "document_id": "lebo101", "physical_page_number": 1},
        ]
        self._write_pages(self.valid_entries)

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _make_pdf(path: Path, count: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pdf = pymupdf.open()
        for _ in range(count):
            pdf.new_page()
        pdf.save(path)
        pdf.close()

    def _write_pages(self, entries: list[dict]) -> None:
        self.pages.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")

    def _audit(self, root: Path | None = None):
        return audit_dataset(self.data / "manifest.json", self.pages, root or self.dataset)

    def test_valid_dataset_counts_each_class(self) -> None:
        report = self._audit()
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(report.found_pdfs, {11: 1, 12: 1})
        self.assertEqual(report.opened_pdfs, {11: 1, 12: 1})
        self.assertEqual(report.counted_pages, {11: 2, 12: 1})
        self.assertEqual(report.unique_page_ids, 3)

    def test_empty_pdf_folder_reports_missing_pdfs(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        report = self._audit(empty)
        self.assertFalse(report.ok)
        self.assertEqual(report.found_pdfs, {11: 0, 12: 0})
        self.assertTrue(any("Missing PDF for kebo101" in error for error in report.errors))

    def test_duplicate_page_ids_and_positions_are_rejected(self) -> None:
        self._write_pages([self.valid_entries[0], self.valid_entries[0], self.valid_entries[2]])
        report = self._audit()
        self.assertFalse(report.ok)
        self.assertGreater(report.duplicate_page_ids, 0)
        self.assertGreater(report.duplicate_positions, 0)

    def test_noncanonical_page_id_is_rejected(self) -> None:
        broken = [dict(row) for row in self.valid_entries]
        broken[0]["page_id"] = "wrong-page-id"
        self._write_pages(broken)
        report = self._audit()
        self.assertTrue(any("Non-canonical Page ID" in error for error in report.errors))

    def test_unlisted_pdf_is_reported(self) -> None:
        self._make_pdf(self.dataset / "NCERT_RAG_DATA/Class_11/Biology/extra.pdf", 1)
        report = self._audit()
        self.assertTrue(any("Unlisted Class 11 PDF" in error for error in report.errors))

    def test_page_count_mismatch_is_reported(self) -> None:
        self._make_pdf(self.dataset / "NCERT_RAG_DATA/Class_11/Biology/The Living World.pdf", 1)
        report = self._audit()
        self.assertTrue(any("Page-count mismatch for kebo101" in error for error in report.errors))


if __name__ == "__main__":
    unittest.main()
