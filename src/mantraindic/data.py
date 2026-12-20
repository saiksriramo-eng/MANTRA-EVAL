"""OpenMantra dataset loader, stable region IDs, and book-level 5-fold splits."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RegionRecord:
    """Single ground-truth text region from OpenMantra."""

    region_id: str
    book_title: str
    page_index: int
    region_index: int
    image_path: Path
    box_xyxy: tuple[int, int, int, int]
    text_ja: str
    text_en: str
    text_zh: str


@dataclass(frozen=True)
class PageRecord:
    """Single manga page from OpenMantra."""

    page_id: str
    book_title: str
    page_index: int
    image_path: Path
    regions: list[RegionRecord]


def make_region_id(book_title: str, page_index: int, region_index: int) -> str:
    """Return stable region ID: {book_title}:{page_index:03d}:{region_index:03d}."""
    return f"{book_title}:{page_index:03d}:{region_index:03d}"


def make_page_id(book_title: str, page_index: int) -> str:
    """Return stable page ID: {book_title}:{page_index:03d}."""
    return f"{book_title}:{page_index:03d}"


def find_annotation_file(dataset_dir: str | Path) -> Path:
    """Locate annotation.json or annotations.json inside dataset_dir."""
    root = Path(dataset_dir)
    for name in ("annotation.json", "annotations.json"):
        candidate = root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Neither annotation.json nor annotations.json found in {root}"
    )


def load_dataset(dataset_dir: str | Path) -> list[PageRecord]:
    """Load all pages and regions from OpenMantra."""
    root = Path(dataset_dir)
    ann_path = find_annotation_file(root)
    with ann_path.open("r", encoding="utf-8") as f:
        raw_books: list[dict[str, Any]] = json.load(f)

    pages: list[PageRecord] = []
    for book in raw_books:
        book_title = book["book_title"]
        for page in book.get("pages", []):
            page_index = int(page["page_index"])
            rel_img = page["image_paths"]["ja"]
            img_path = root / rel_img
            page_id = make_page_id(book_title, page_index)
            regions: list[RegionRecord] = []
            for idx, item in enumerate(page.get("text", [])):
                x = int(item["x"])
                y = int(item["y"])
                w = int(item["w"])
                h = int(item["h"])
                regions.append(
                    RegionRecord(
                        region_id=make_region_id(book_title, page_index, idx),
                        book_title=book_title,
                        page_index=page_index,
                        region_index=idx,
                        image_path=img_path,
                        box_xyxy=(x, y, x + w, y + h),
                        text_ja=item.get("text_ja", ""),
                        text_en=item.get("text_en", ""),
                        text_zh=item.get("text_zh", ""),
                    )
                )
            pages.append(
                PageRecord(
                    page_id=page_id,
                    book_title=book_title,
                    page_index=page_index,
                    image_path=img_path,
                    regions=regions,
                )
            )
    return pages


def build_book_folds(pages: list[PageRecord]) -> dict[str, Any]:
    """Build leave-one-book-out 5-fold cross-validation splits."""
    books = sorted({p.book_title for p in pages})
    folds: list[dict[str, Any]] = []
    for fold_idx, test_book in enumerate(books):
        train_books = [b for b in books if b != test_book]
        test_pages = [p.page_id for p in pages if p.book_title == test_book]
        train_pages = [p.page_id for p in pages if p.book_title != test_book]
        test_regions = [
            r.region_id
            for p in pages
            if p.book_title == test_book
            for r in p.regions
        ]
        train_regions = [
            r.region_id
            for p in pages
            if p.book_title != test_book
            for r in p.regions
        ]
        folds.append(
            {
                "fold": fold_idx,
                "test_book": test_book,
                "train_books": train_books,
                "test_pages": test_pages,
                "train_pages": train_pages,
                "test_regions": test_regions,
                "train_regions": train_regions,
            }
        )
    return {"books": books, "folds": folds}


def save_folds(folds: dict[str, Any], out_path: str | Path) -> Path:
    """Persist folds.json."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(folds, f, indent=2)
    return path


def load_folds(path: str | Path) -> dict[str, Any]:
    """Load folds.json."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def export_gold_draft(
    pages: list[PageRecord],
    out_csv: str | Path,
    per_book: int = 45,
    max_words: int = 12,
    seed: int = 42,
) -> Path:
    """Export a balanced draft CSV for owner-written Hindi/Telugu gold references.

    Prioritises short lines (up to max_words) with equal representation per book.
    Never fills in Hindi or Telugu references itself (left blank for the owner).
    """
    import random

    rng = random.Random(seed)
    by_book: dict[str, list[RegionRecord]] = {}
    for p in pages:
        for r in p.regions:
            en = r.text_en.strip()
            if not en:
                continue
            if len(en.split()) <= max_words:
                by_book.setdefault(r.book_title, []).append(r)

    selected: list[RegionRecord] = []
    for book in sorted(by_book):
        pool = by_book[book]
        rng.shuffle(pool)
        selected.extend(pool[:per_book])

    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "region_id",
        "text_en",
        "hi",
        "te",
        "status",
        "register_note",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in selected:
            writer.writerow(
                {
                    "region_id": r.region_id,
                    "text_en": r.text_en,
                    "hi": "",
                    "te": "",
                    "status": "draft",
                    "register_note": "",
                    "notes": "",
                }
            )
    return path
