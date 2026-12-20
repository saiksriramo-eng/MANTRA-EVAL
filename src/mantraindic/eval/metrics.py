"""Evaluation metrics: chrF++ (word_order=2), paired bootstrap, and blind rating sheet."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from sacrebleu.metrics import CHRF


def compute_chrf_pp(hypotheses: list[str], references: list[str]) -> float:
    """Compute corpus-level chrF++ (word_order=2) using sacrebleu."""
    if not hypotheses or not references:
        return 0.0
    metric = CHRF(word_order=2)
    score = metric.corpus_score(hypotheses, [references])
    return float(score.score)


def paired_bootstrap_chrf(
    sys_a: list[str],
    sys_b: list[str],
    references: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap resampling comparing sys_a minus sys_b chrF++."""
    n = len(references)
    if n == 0:
        return {"diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        a_sub = [sys_a[i] for i in idxs]
        b_sub = [sys_b[i] for i in idxs]
        r_sub = [references[i] for i in idxs]
        diffs.append(compute_chrf_pp(a_sub, r_sub) - compute_chrf_pp(b_sub, r_sub))
    diffs.sort()
    lo = diffs[int(0.025 * n_resamples)]
    hi = diffs[int(0.975 * n_resamples)]
    mean_d = sum(diffs) / len(diffs)
    p_val = sum(1 for d in diffs if d <= 0) / len(diffs)
    return {
        "diff_mean": round(mean_d, 3),
        "ci_low": round(lo, 3),
        "ci_high": round(hi, 3),
        "p_value": round(p_val, 4),
    }


def generate_blind_rating_sheet(
    items: list[dict[str, Any]],
    sheet_csv: str | Path,
    key_csv: str | Path,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create a shuffled blind rating sheet (Appendix D) and separate system-key CSV."""
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    sheet_path = Path(sheet_csv)
    key_path = Path(key_csv)
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        sheet_path.open("w", encoding="utf-8", newline="") as sf,
        key_path.open("w", encoding="utf-8", newline="") as kf,
    ):
        sw = csv.DictWriter(
            sf,
            fieldnames=[
                "sample_id",
                "lang",
                "source_ja_or_en",
                "output",
                "adequacy_1_5",
                "fluency_1_5",
                "register_ok_y_n",
                "reads_naturally_in_bubble_y_n",
                "comment",
            ],
        )
        kw = csv.DictWriter(kf, fieldnames=["sample_id", "region_id", "system"])
        sw.writeheader()
        kw.writeheader()
        for idx, item in enumerate(shuffled):
            sample_id = f"S{idx:04d}"
            sw.writerow(
                {
                    "sample_id": sample_id,
                    "lang": item["lang"],
                    "source_ja_or_en": item["source"],
                    "output": item["output"],
                    "adequacy_1_5": "",
                    "fluency_1_5": "",
                    "register_ok_y_n": "",
                    "reads_naturally_in_bubble_y_n": "",
                    "comment": "",
                }
            )
            kw.writerow(
                {
                    "sample_id": sample_id,
                    "region_id": item["region_id"],
                    "system": item["system"],
                }
            )
    return sheet_path, key_path
