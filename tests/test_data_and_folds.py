"""Tests for OpenMantra dataset loader, region IDs, and book-level 5-fold splits."""

from pathlib import Path

from mantraindic.data import build_book_folds, load_dataset, make_region_id


def test_make_region_id():
    assert make_region_id("tojime_no_siora", 1, 0) == "tojime_no_siora:001:000"


def test_load_dataset_and_book_folds():
    ds_dir = Path("data/raw/open-mantra-dataset")
    if not ds_dir.exists():
        return
    pages = load_dataset(ds_dir)
    assert len(pages) == 214
    total_regions = sum(len(p.regions) for p in pages)
    assert total_regions == 1592

    folds_obj = build_book_folds(pages)
    assert len(folds_obj["books"]) == 5
    assert len(folds_obj["folds"]) == 5

    for f in folds_obj["folds"]:
        train_r = set(f["train_regions"])
        test_r = set(f["test_regions"])
        assert train_r.isdisjoint(test_r), f"Region leakage in fold {f['fold']}"
        assert len(train_r) + len(test_r) == total_regions

        train_p = set(f["train_pages"])
        test_p = set(f["test_pages"])
        assert train_p.isdisjoint(test_p), f"Page leakage in fold {f['fold']}"
