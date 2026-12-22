"""Phase 2 evaluation runner: gold-set translation (S1/S2/S3), oracles, and script-effect."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mantraindic.bubble import estimate_bubble_interior
from mantraindic.data import PageRecord, RegionRecord, load_folds
from mantraindic.eval.metrics import (
    compute_chrf_pp,
    generate_blind_rating_sheet,
    paired_bootstrap_chrf,
)
from mantraindic.ocr import MangaOcrWrapper
from mantraindic.translate.indictrans import IndicTransTranslator
from mantraindic.translate.llm import LlmTranslator
from mantraindic.translate.select import select_candidate
from mantraindic.typeset import create_renderer


def load_gold_rows(gold_csv: str | Path) -> list[dict[str, str]]:
    """Load reviewed/verified rows from data/gold/hi_te_gold.csv."""
    with Path(gold_csv).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        r
        for r in rows
        if (r.get("status", "").strip().lower() in {"reviewed", "verified"})
    ]


def evaluate_translation(
    cfg: dict[str, Any],
    pages: list[PageRecord],
    systems: list[str],
    lang: str,
    fold_idx: int = -1,
    oracle_ja: bool = True,
) -> dict[str, Any]:
    """Evaluate translation systems (S1, S2, S3) against gold references across folds."""
    gold_rows = load_gold_rows(cfg["paths"]["gold"])
    gold_by_id = {r["region_id"]: r for r in gold_rows}
    folds_data = load_folds(cfg["paths"]["splits"])

    # Index pages and regions
    page_by_id = {p.page_id: p for p in pages}
    region_by_id: dict[str, tuple[PageRecord, int, RegionRecord]] = {}
    for p in pages:
        for idx, r in enumerate(p.regions):
            region_by_id[r.region_id] = (p, idx, r)

    # Filter gold regions that exist in dataset
    target_ids = [rid for rid in gold_by_id if rid in region_by_id]
    if fold_idx >= 0:
        test_set = set(folds_data["folds"][fold_idx]["test_regions"])
        target_ids = [rid for rid in target_ids if rid in test_set]

    tr_cfg = cfg["translate"]
    ts_cfg = cfg["typeset"]
    b_cfg = cfg["bubble"]
    n_best = int(tr_cfg.get("n_best", 5))
    ctx_prev = int(tr_cfg.get("context_prev", 3))
    ctx_next = int(tr_cfg.get("context_next", 1))
    min_px = int(ts_cfg.get("min_font_px", 11))
    max_px = int(ts_cfg.get("max_font_px", 40))
    lh = float(ts_cfg.get("line_height", {}).get(lang, 1.45))

    indictrans = IndicTransTranslator(
        model_name=tr_cfg.get("indictrans_model", "ai4bharat/indictrans2-en-indic-dist-200M")
    )
    llm = LlmTranslator(
        model_name=tr_cfg.get("llm_model", "gemini-3.5-flash-lite"),
        characters_path=cfg["paths"].get("characters", "configs/characters.yaml"),
    )
    ocr = MangaOcrWrapper(
        pad_ratio=float(cfg["ocr"].get("pad_ratio", 0.04)),
        min_ink_ratio=float(cfg["ocr"].get("min_ink_ratio", 0.01)),
    )
    renderer = create_renderer(
        fonts_dir=cfg["paths"]["fonts"],
        font_map=ts_cfg["fonts"],
        backend=ts_cfg.get("backend", "auto"),
    )

    outputs_dir = Path(cfg["paths"]["outputs"]) / "metrics"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg["paths"]["work"]) / "translate_eval"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ocr_cache_file = cache_dir / "ocr_ja.json"
    ocr_cached: dict[str, str] = {}
    if not oracle_ja and ocr_cache_file.exists():
        ocr_cached = json.loads(ocr_cache_file.read_text(encoding="utf-8"))

    # Cache fit_rect and OCR text per gold region
    fit_rects: dict[str, tuple[int, int, int, int]] = {}
    ja_texts: dict[str, str] = {}
    img_cache: dict[str, np.ndarray] = {}
    ocr_dirty = False

    for rid in target_ids:
        p, _idx, r = region_by_id[rid]
        if p.page_id not in img_cache:
            img_cache[p.page_id] = np.array(Image.open(p.image_path).convert("RGB"))
        img_rgb = img_cache[p.page_id]
        interior = estimate_bubble_interior(
            img_rgb,
            r.box_xyxy,
            bright_threshold=int(b_cfg.get("bright_threshold", 200)),
            safety_margin_ratio=float(b_cfg.get("safety_margin_ratio", 0.06)),
            free_text_expand_ratio=float(b_cfg.get("free_text_expand_ratio", 0.25)),
        )
        fit_rects[rid] = interior.fit_rect
        if oracle_ja:
            ja_texts[rid] = r.text_ja
        else:
            if rid not in ocr_cached:
                ocr_cached[rid] = ocr.read_region(img_rgb, r.box_xyxy).text_ja
                ocr_dirty = True
            ja_texts[rid] = ocr_cached[rid]

    if ocr_dirty:
        ocr_cache_file.write_text(
            json.dumps(ocr_cached, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    sys_hyps: dict[str, dict[str, str]] = {}
    sys_fonts: dict[str, list[int]] = {}
    sys_overflows: dict[str, int] = {}

    for sys_name in systems:
        hyps: dict[str, str] = {}
        fonts: list[int] = []
        overflows = 0

        # Check cache for this (system, lang, oracle_ja) — ignore empty failed entries so they retry
        cache_file = cache_dir / f"{sys_name}_{lang}_{'o_ja' if oracle_ja else 'ocr'}.json"
        cached: dict[str, list[str]] = {}
        if cache_file.exists():
            raw_cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached = {k: v for k, v in raw_cached.items() if v}

        if sys_name == "S3":
            missing_ids = [rid for rid in target_ids if rid not in cached]
            if missing_ids:
                en_sents = [region_by_id[rid][2].text_en for rid in missing_ids]
                batch_cands = indictrans.translate_nbest(en_sents, tgt_lang=lang, n_best=n_best)
                for rid, cands in zip(missing_ids, batch_cands):
                    cached[rid] = cands
                cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        elif sys_name == "S1":
            missing_ids = [rid for rid in target_ids if rid not in cached]
            if missing_ids:
                en_cache_file = cache_dir / f"S1_en_{'o_ja' if oracle_ja else 'ocr'}.json"
                en_cached: dict[str, str] = {}
                if en_cache_file.exists():
                    en_cached = {
                        k: v for k, v in json.loads(en_cache_file.read_text(encoding="utf-8")).items() if v
                    }
                # Batch-translate missing S1 JA->EN lines in chunks of 15 to respect API RPM limits
                need_en = [rid for rid in missing_ids if rid not in en_cached]
                if llm.available and need_en:
                    for start in range(0, len(need_en), 15):
                        chunk_ids = need_en[start : start + 15]
                        batch_items = [
                            {
                                "region_id": rid,
                                "book_title": region_by_id[rid][0].book_title,
                                "text_ja": ja_texts[rid],
                            }
                            for rid in chunk_ids
                        ]
                        res_map = llm.translate_ja_to_en_batch(batch_items)
                        for rid in chunk_ids:
                            if rid in res_map and res_map[rid]:
                                en_cached[rid] = res_map[rid]
                        en_cache_file.write_text(
                            json.dumps(en_cached, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )

                en_list: list[str] = []
                for rid in missing_ids:
                    if rid in en_cached:
                        en_list.append(en_cached[rid])
                    else:
                        en_list.append(region_by_id[rid][2].text_en)
                batch_cands = indictrans.translate_nbest(en_list, tgt_lang=lang, n_best=n_best)
                for rid, cands in zip(missing_ids, batch_cands):
                    if cands:
                        cached[rid] = cands
                cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        elif sys_name == "S2":
            missing_ids = [rid for rid in target_ids if rid not in cached]
            if missing_ids:
                o_ja_cached: dict[str, list[str]] = {}
                if not oracle_ja:
                    o_ja_file = cache_dir / f"S2_{lang}_o_ja.json"
                    if o_ja_file.exists():
                        o_ja_cached = {
                            k: v
                            for k, v in json.loads(o_ja_file.read_text(encoding="utf-8")).items()
                            if v
                        }
                for i_m, rid in enumerate(missing_ids):
                    p, idx, r = region_by_id[rid]
                    if not oracle_ja and ja_texts[rid] == r.text_ja and rid in o_ja_cached:
                        cached[rid] = o_ja_cached[rid]
                        continue
                    prev_l = [x.text_ja for x in p.regions[max(0, idx - ctx_prev) : idx]]
                    next_l = [x.text_ja for x in p.regions[idx + 1 : idx + 1 + ctx_next]]
                    if llm.available:
                        cands, _ = llm.translate_ja_to_indic(
                            rid, p.book_title, ja_texts[rid], lang, prev_l, next_l, n_best=n_best
                        )
                    else:
                        cands = []
                    if cands:
                        cached[rid] = cands
                    if (i_m + 1) % 10 == 0:
                        cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
                cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            raise ValueError(f"Unknown system: {sys_name}")

        for rid in target_ids:
            cands = cached.get(rid, [])
            sel = select_candidate(
                cands,
                lang=lang,
                fit_rect=fit_rects[rid],
                renderer=renderer,
                min_font_px=min_px,
                max_font_px=max_px,
                line_height=lh,
            )
            hyps[rid] = sel.text
            fonts.append(sel.fit.font_px)
            if sel.fit.overflow:
                overflows += 1

        sys_hyps[sys_name] = hyps
        sys_fonts[sys_name] = fonts
        sys_overflows[sys_name] = overflows

    # Compute per-book and corpus chrF++
    summary_rows: list[dict[str, Any]] = []
    for sys_name in systems:
        all_h = [sys_hyps[sys_name][rid] for rid in target_ids]
        all_r = [gold_by_id[rid][lang] for rid in target_ids]
        corpus_chrf = compute_chrf_pp(all_h, all_r)

        book_scores: list[float] = []
        for f_obj in folds_data["folds"]:
            book = f_obj["test_book"]
            b_ids = [rid for rid in target_ids if rid.startswith(f"{book}:")]
            if not b_ids:
                continue
            b_score = compute_chrf_pp(
                [sys_hyps[sys_name][rid] for rid in b_ids],
                [gold_by_id[rid][lang] for rid in b_ids],
            )
            book_scores.append(b_score)
            summary_rows.append(
                {
                    "system": sys_name,
                    "lang": lang,
                    "scope": book,
                    "n": len(b_ids),
                    "chrf_pp": round(b_score, 3),
                    "fit_rate": "",
                    "median_font_px": "",
                }
            )

        n_tot = max(1, len(target_ids))
        fit_rate = 1.0 - (sys_overflows[sys_name] / n_tot)
        med_px = float(np.median(sys_fonts[sys_name])) if sys_fonts[sys_name] else 0.0
        summary_rows.append(
            {
                "system": sys_name,
                "lang": lang,
                "scope": "ALL_CORPUS",
                "n": len(target_ids),
                "chrf_pp": round(corpus_chrf, 3),
                "fit_rate": round(fit_rate, 4),
                "median_font_px": round(med_px, 1),
            }
        )
        if book_scores:
            summary_rows.append(
                {
                    "system": sys_name,
                    "lang": lang,
                    "scope": "MACRO_5BOOK_MEAN",
                    "n": len(target_ids),
                    "chrf_pp": round(sum(book_scores) / len(book_scores), 3),
                    "fit_rate": round(fit_rate, 4),
                    "median_font_px": round(med_px, 1),
                }
            )

    suffix = "" if oracle_ja else "_ocr"
    if fold_idx >= 0:
        suffix += f"_fold{fold_idx}"
    out_csv = outputs_dir / f"translate_summary_{lang}{suffix}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["system", "lang", "scope", "n", "chrf_pp", "fit_rate", "median_font_px"],
        )
        w.writeheader()
        w.writerows(summary_rows)

    # Paired bootstrap if >= 2 systems
    bootstrap: dict[str, Any] = {}
    if len(systems) >= 2:
        refs = [gold_by_id[rid][lang] for rid in target_ids]
        for i in range(len(systems)):
            for j in range(i + 1, len(systems)):
                sa, sb = systems[i], systems[j]
                ha = [sys_hyps[sa][rid] for rid in target_ids]
                hb = [sys_hyps[sb][rid] for rid in target_ids]
                bootstrap[f"{sa}_vs_{sb}"] = paired_bootstrap_chrf(ha, hb, refs)

    if oracle_ja and fold_idx < 0:
        # Blind rating sheet (60 regions sampled)
        blind_items: list[dict[str, Any]] = []
        sample_ids = target_ids[:60]
        for rid in sample_ids:
            src = region_by_id[rid][2].text_en
            for sys_name in systems:
                blind_items.append(
                    {
                        "region_id": rid,
                        "lang": lang,
                        "source": src,
                        "output": sys_hyps[sys_name][rid],
                        "system": sys_name,
                    }
                )
        eval_dir = Path(cfg["paths"]["outputs"]) / "eval"
        generate_blind_rating_sheet(
            blind_items,
            eval_dir / f"blind_rating_{lang}.csv",
            eval_dir / f"blind_rating_key_{lang}.csv",
            seed=int(cfg.get("seed", 42)),
        )

    if hasattr(renderer, "close"):
        renderer.close()

    return {
        "lang": lang,
        "n_regions": len(target_ids),
        "summary_csv": str(out_csv),
        "bootstrap": bootstrap,
        "corpus": [r for r in summary_rows if r["scope"] in {"ALL_CORPUS", "MACRO_5BOOK_MEAN"}],
    }


def evaluate_end_to_end(
    cfg: dict[str, Any],
    pages: list[PageRecord],
    page_ids: list[str],
    langs: list[str] | None = None,
    system: str = "S2",
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full non-oracle pipeline (oracle_boxes=False, oracle_ja=False) across page_ids.

    Caches per-page JSON/PNG outputs incrementally under out_dir and aggregates
    fit rate, median font size, script purity, SFX skips, and stage timings.
    """
    from mantraindic.pipeline import MantraPipeline, _is_punctuation_or_empty
    from mantraindic.translate.select import is_target_script_pure

    langs = langs or ["hi", "te"]
    e2e_dir = Path(out_dir or (Path(cfg["paths"]["outputs"]) / "e2e_non_oracle"))
    e2e_dir.mkdir(parents=True, exist_ok=True)
    page_by_id = {p.page_id: p for p in pages}
    target_pages = [page_by_id[pid] for pid in page_ids if pid in page_by_id]

    pipe = MantraPipeline(cfg)
    per_page_results: dict[str, list[dict[str, Any]]] = {lg: [] for lg in langs}
    try:
        for lg in langs:
            for p in target_pages:
                safe = p.page_id.replace(":", "_")
                json_file = e2e_dir / f"{safe}_{lg}.json"
                if json_file.exists():
                    cached_res = json.loads(json_file.read_text(encoding="utf-8"))
                    regs = cached_res.get("regions", [])
                    all_ok = all(
                        bool(r.get("text_target"))
                        or ("sfx_suspected" in r.get("failure_codes", []))
                        or _is_punctuation_or_empty(r.get("text_ja", ""))
                        for r in regs
                    )
                    if all_ok:
                        per_page_results[lg].append(cached_res)
                        continue
                res = pipe.run_page(
                    p,
                    lang=lg,
                    system=system,
                    out_dir=e2e_dir,
                    oracle_boxes=False,
                    oracle_ja=False,
                )
                per_page_results[lg].append(res)
    finally:
        if hasattr(pipe.renderer, "close"):
            pipe.renderer.close()

    summary_by_lang: dict[str, Any] = {}
    for lg in langs:
        all_regs = [r for res in per_page_results[lg] for r in res.get("regions", [])]
        sfx_count = sum(1 for r in all_regs if "sfx_suspected" in r.get("failure_codes", []))
        trans_regs = [r for r in all_regs if r.get("text_target")]
        fit_ok = sum(1 for r in trans_regs if not r.get("overflow", False))
        pure_ok = sum(
            1 for r in trans_regs if is_target_script_pure(r.get("text_target", ""), lg)
        )
        fonts = [int(r["font_px"]) for r in trans_regs if r.get("font_px", 0) > 0]
        timings = {
            k: round(
                float(np.mean([r["timings_ms"][k] for r in all_regs if k in r.get("timings_ms", {})])),
                2,
            )
            if all_regs
            else 0.0
            for k in ("detect", "ocr", "translate", "typeset")
        }

        by_book: dict[str, Any] = {}
        for res in per_page_results[lg]:
            bk = res["page"].split(":")[0]
            b_entry = by_book.setdefault(bk, {"pages": 0, "regions": 0, "translated": 0, "fit_ok": 0, "pure_ok": 0})
            b_entry["pages"] += 1
            for r in res.get("regions", []):
                b_entry["regions"] += 1
                if r.get("text_target"):
                    b_entry["translated"] += 1
                    if not r.get("overflow", False):
                        b_entry["fit_ok"] += 1
                    if is_target_script_pure(r.get("text_target", ""), lg):
                        b_entry["pure_ok"] += 1

        summary_by_lang[lg] = {
            "pages": len(per_page_results[lg]),
            "detected_regions": len(all_regs),
            "sfx_skipped": sfx_count,
            "translated": len(trans_regs),
            "fit_rate": round(fit_ok / len(trans_regs), 4) if trans_regs else 0.0,
            "script_pure_rate": round(pure_ok / len(trans_regs), 4) if trans_regs else 0.0,
            "median_font_px": float(np.median(fonts)) if fonts else 0.0,
            "mean_region_timings_ms": timings,
            "by_book": by_book,
        }

    out_summary = Path(cfg["paths"]["outputs"]) / "metrics" / "e2e_non_oracle_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary_by_lang, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_by_lang
