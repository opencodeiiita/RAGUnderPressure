#!/usr/bin/env python3
"""Audit NCERT Biology PDF counts and canonical Page ID coverage for Task 02."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CLASSES = (11, 12)


class InputError(Exception):
    """Raised when a metadata input is missing or malformed."""


@dataclass(frozen=True)
class Document:
    document_id: str
    class_number: int
    chapter_number: int
    relative_path: str
    expected_pages: int
    sha256: str | None = None


@dataclass
class AuditReport:
    corpus_version: str
    expected_pdfs: dict[int, int] = field(default_factory=lambda: {c: 0 for c in CLASSES})
    found_pdfs: dict[int, int] = field(default_factory=lambda: {c: 0 for c in CLASSES})
    opened_pdfs: dict[int, int] = field(default_factory=lambda: {c: 0 for c in CLASSES})
    expected_pages: dict[int, int] = field(default_factory=lambda: {c: 0 for c in CLASSES})
    counted_pages: dict[int, int] = field(default_factory=lambda: {c: 0 for c in CLASSES})
    registry_entries: int = 0
    unique_page_ids: int = 0
    duplicate_page_ids: int = 0
    duplicate_positions: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def read_manifest(path: Path) -> tuple[str, list[Document]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InputError(f"Manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"Invalid manifest JSON: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("documents"), list):
        raise InputError("Manifest must contain a documents array.")
    version = raw.get("corpus_version")
    if not isinstance(version, str) or not version.strip():
        raise InputError("Manifest is missing corpus_version.")

    docs: list[Document] = []
    ids: set[str] = set()
    paths: set[str] = set()
    for number, item in enumerate(raw["documents"], 1):
        if not isinstance(item, dict):
            raise InputError(f"Manifest document #{number} must be an object.")
        doc_id = item.get("document_id")
        cls = item.get("class")
        chapter = item.get("chapter_number")
        rel = item.get("relative_path")
        pages = item.get("physical_page_count")
        digest = item.get("sha256")
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in ids:
            raise InputError(f"Manifest document #{number} has a missing or duplicate document_id.")
        if isinstance(cls, bool) or not isinstance(cls, int) or cls not in CLASSES:
            raise InputError(f"Document {doc_id} has an invalid class.")
        if isinstance(chapter, bool) or not isinstance(chapter, int) or chapter < 1:
            raise InputError(f"Document {doc_id} has an invalid chapter_number.")
        if item.get("subject") != "Biology":
            raise InputError(f"Document {doc_id} is not a Biology chapter.")
        if not isinstance(rel, str) or not rel.strip() or rel in paths:
            raise InputError(f"Document {doc_id} has a missing or duplicate relative_path.")
        if isinstance(pages, bool) or not isinstance(pages, int) or pages < 1:
            raise InputError(f"Document {doc_id} has an invalid physical_page_count.")
        if digest is not None and (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest)):
            raise InputError(f"Document {doc_id} has an invalid SHA-256.")
        ids.add(doc_id)
        paths.add(rel)
        docs.append(Document(doc_id, cls, chapter, rel, pages, digest))
    if not docs:
        raise InputError("Manifest contains no documents.")
    return version, docs


def read_registry(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    errors.append(f"Registry line {line_no} is blank.")
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"Registry line {line_no} has invalid JSON: {exc.msg}.")
                    continue
                if not isinstance(item, dict):
                    errors.append(f"Registry line {line_no} is not an object.")
                    continue
                entries.append(item)
    except FileNotFoundError as exc:
        raise InputError(f"Page registry not found: {path}") from exc
    return entries, errors


def safe_pdf_path(root: Path, relative_path: str) -> Path:
    base = root.resolve()
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe PDF path in manifest: {relative_path}")
    result = (base / relative).resolve()
    if not result.is_relative_to(base):
        raise ValueError(f"PDF path escapes dataset root: {relative_path}")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_registry(version: str, docs: list[Document], rows: list[dict[str, Any]], report: AuditReport) -> None:
    by_id = {doc.document_id: doc for doc in docs}
    ids: Counter[str] = Counter()
    positions: Counter[tuple[str, int]] = Counter()
    seen: dict[str, set[int]] = defaultdict(set)
    report.registry_entries = len(rows)

    for line_no, row in enumerate(rows, 1):
        page_id = row.get("page_id")
        doc_id = row.get("document_id")
        physical = row.get("physical_page_number")
        if not isinstance(page_id, str) or not page_id.strip():
            report.errors.append(f"Registry entry #{line_no} has an invalid page_id.")
            continue
        ids[page_id] += 1
        doc = by_id.get(doc_id) if isinstance(doc_id, str) else None
        if doc is None:
            report.errors.append(f"Registry entry #{line_no} references unknown document_id {doc_id!r}.")
            continue
        if isinstance(physical, bool) or not isinstance(physical, int) or physical < 1:
            report.errors.append(f"Registry entry {page_id} has an invalid physical page number.")
            continue
        positions[(doc_id, physical)] += 1
        seen[doc_id].add(physical)
        expected_id = f"{version}-C{doc.class_number}-BIO-CH{doc.chapter_number:02d}-{doc.document_id}-P{physical:04d}"
        if page_id != expected_id:
            report.errors.append(f"Non-canonical Page ID for {doc_id} page {physical}: expected {expected_id}, got {page_id}.")

    report.unique_page_ids = len(ids)
    report.duplicate_page_ids = sum(count - 1 for count in ids.values() if count > 1)
    report.duplicate_positions = sum(count - 1 for count in positions.values() if count > 1)
    for page_id, count in ids.items():
        if count > 1:
            report.errors.append(f"Duplicate Page ID: {page_id} ({count} entries).")
    for (doc_id, physical), count in positions.items():
        if count > 1:
            report.errors.append(f"Duplicate position: {doc_id} physical page {physical} ({count} entries).")

    for doc in docs:
        actual = seen.get(doc.document_id, set())
        expected = set(range(1, doc.expected_pages + 1))
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing:
            report.errors.append(f"{doc.document_id}: missing registry positions {', '.join(map(str, missing))}.")
        if extra:
            report.errors.append(f"{doc.document_id}: out-of-range registry positions {', '.join(map(str, extra))}.")
    expected_rows = sum(doc.expected_pages for doc in docs)
    if len(rows) != expected_rows:
        report.errors.append(f"Registry has {len(rows)} entries; manifest expects {expected_rows}.")


def audit_dataset(manifest_path: Path, pages_path: Path, dataset_root: Path, check_sha256: bool = False) -> AuditReport:
    version, docs = read_manifest(manifest_path)
    rows, registry_errors = read_registry(pages_path)
    report = AuditReport(version)
    report.errors.extend(registry_errors)
    for doc in docs:
        report.expected_pdfs[doc.class_number] += 1
        report.expected_pages[doc.class_number] += doc.expected_pages
    validate_registry(version, docs, rows, report)

    discovered: dict[int, set[Path]] = {}
    for cls in CLASSES:
        folder = dataset_root / "NCERT_RAG_DATA" / f"Class_{cls}"
        discovered[cls] = {p.resolve() for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"} if folder.exists() else set()
        report.found_pdfs[cls] = len(discovered[cls])
    expected_paths: dict[int, set[Path]] = {cls: set() for cls in CLASSES}

    for doc in docs:
        try:
            pdf_path = safe_pdf_path(dataset_root, doc.relative_path)
        except ValueError as exc:
            report.errors.append(str(exc))
            continue
        expected_paths[doc.class_number].add(pdf_path)
        if not pdf_path.is_file():
            report.errors.append(f"Missing PDF for {doc.document_id}: {doc.relative_path}")
            continue
        try:
            import pymupdf
            with pymupdf.open(str(pdf_path)) as pdf:
                if pdf.is_encrypted:
                    report.errors.append(f"Encrypted PDF cannot be inspected: {doc.relative_path}")
                    continue
                page_count = pdf.page_count
        except ImportError as exc:
            raise InputError("PyMuPDF is missing. Install task02/requirements.txt.") from exc
        except Exception as exc:
            report.errors.append(f"Could not open {doc.relative_path}: {exc}")
            continue
        report.opened_pdfs[doc.class_number] += 1
        report.counted_pages[doc.class_number] += page_count
        if page_count != doc.expected_pages:
            report.errors.append(f"Page-count mismatch for {doc.document_id}: expected {doc.expected_pages}, found {page_count}.")
        if check_sha256 and doc.sha256 and sha256_file(pdf_path).lower() != doc.sha256.lower():
            report.errors.append(f"SHA-256 mismatch for {doc.document_id}.")

    for cls in CLASSES:
        for extra in sorted(discovered[cls] - expected_paths[cls]):
            report.errors.append(f"Unlisted Class {cls} PDF: {extra}")
        if report.found_pdfs[cls] != report.expected_pdfs[cls]:
            report.errors.append(f"Class {cls} PDF count mismatch: manifest={report.expected_pdfs[cls]}, folder={report.found_pdfs[cls]}.")
    return report


def print_report(report: AuditReport) -> None:
    print(f"Dataset version: {report.corpus_version}\n")
    print("Collection       PDFs found/opened      Physical pages counted")
    print("---------------  --------------------  -----------------------")
    for cls in CLASSES:
        print(f"Class {cls:<9} {report.found_pdfs[cls]:>3}/{report.expected_pdfs[cls]:<3} found; {report.opened_pdfs[cls]:>3} opened      {report.counted_pages[cls]:>3}/{report.expected_pages[cls]:<3} expected")
    print(f"Total           {sum(report.found_pdfs.values()):>3}/{sum(report.expected_pdfs.values()):<3} found; {sum(report.opened_pdfs.values()):>3} opened      {sum(report.counted_pages.values()):>3}/{sum(report.expected_pages.values()):<3} expected")
    print(f"\nPage registry: {report.registry_entries} entries, {report.unique_page_ids} unique Page IDs, {report.duplicate_page_ids} duplicate IDs, {report.duplicate_positions} duplicate positions")
    if report.errors:
        print(f"\nValidation errors ({len(report.errors)}):")
        for error in report.errors:
            print(f"  - {error}")
        print("\nResult: FAILED")
    else:
        print("\nResult: PASSED — PDFs and registry match the manifest.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count NCERT Biology PDFs and validate canonical Page IDs.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--pages", type=Path, default=Path("data/pages.jsonl"))
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--check-sha256", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = audit_dataset(args.manifest, args.pages, args.dataset_root, args.check_sha256)
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
