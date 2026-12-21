"""Command-line interface for MantraIndic."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import typer
from PIL import Image

from mantraindic.bubble import bubble_proxy_ok, estimate_bubble_interior
from mantraindic.config import load_config
from mantraindic.data import (
    build_book_folds,
    export_gold_draft,
    load_dataset,
    load_folds,
    save_folds,
)
from mantraindic.detect import (
    ComicTextDetectorWrapper,
    centre_hit_recall,
    load_or_run_detect,
    match_boxes,
)
from mantraindic.doctor import run_doctor
from mantraindic.ocr import MangaOcrWrapper, compute_cer, normalize_ja
from mantraindic.pipeline import MantraPipeline

app = typer.Typer(help="MantraIndic: Manga translation & Indic typesetting evaluation CLI.")


@app.command()
def doctor(
    config: str = typer.Option("configs/default.yaml", help="Path to config YAML."),
    skip_models: bool = typer.Option(False, help="Skip heavy model loading checks."),
) -> None:
    """Verify environment, fonts, Playwright, dataset, and model loading."""
    ok = run_doctor(config_path=config, load_models=not skip_models)
    if not ok:
        raise typer.Exit(code=1)


@app.command()
def demo(
    host: str = typer.Option("127.0.0.1", help="Host interface to bind."),
    port: int = typer.Option(8765, help="Port for local demo web UI."),
    open_browser: bool = typer.Option(True, help="Automatically open browser tab."),
    config: str = typer.Option("configs/default.yaml", help="Path to config YAML."),
) -> None:
    """Launch the interactive MantraIndic Demo Web UI."""
    from mantraindic.demo import run_demo_server

    run_demo_server(host=host, port=port, config_path=config, open_browser=open_browser)


@app.command("prepare-splits")
def prepare_splits(
    config: str = typer.Option("configs/default.yaml", help="Path to config YAML."),
) -> None:
    """Build and save book-level 5-fold cross-validation splits (folds.json)."""
    cfg = load_config(config)
    pages = load_dataset(cfg["paths"]["dataset"])
    folds = build_book_folds(pages)
    out = save_folds(folds, cfg["paths"]["splits"])
    typer.echo(f"Saved {len(folds['folds'])} book-level folds to {out}")


@app.command("export-gold-draft")
def export_gold_draft_cmd(
    config: str = typer.Option("configs/default.yaml", help="Path to config YAML."),
    per_book: int = typer.Option(45, help="Number of short lines to sample per book."),
    max_words: int = typer.Option(12, help="Maximum English word count."),
) -> None:
    """Export draft gold CSV (empty hi/te columns) for owner translation."""
    cfg = load_config(config)
    pages = load_dataset(cfg["paths"]["dataset"])
    out = export_gold_draft(
        pages,
        cfg["paths"]["gold"],
        per_book=per_book,
        max_words=max_words,
        seed=int(cfg.get("seed", 42)),
    )
    typer.echo(f"Exported gold draft to {out}")


@app.command()
def run(
    page: str = typer.Option(..., help="Page ID '<book_title>:<page_index>' (e.g. tojime_no_siora:001)."),
    lang: str = typer.Option("hi", help="Target language: hi or te."),
    system: str = typer.Option("S1", help="Translation system: S1, S2, or S3."),
    out: str = typer.Option("outputs/run1", help="Output directory."),
    oracle_boxes: bool = typer.Option(False, help="Use ground-truth boxes instead of detector."),
    oracle_ja: bool = typer.Option(False, help="Use ground-truth Japanese text instead of OCR."),
    config: str = typer.Option("configs/default.yaml", help="Path to config YAML."),
) -> None:
    """Run the end-to-end pipeline on a single page."""
    cfg = load_config(config)
    pages = load_dataset(cfg["paths"]["dataset"])
    matches = [p for p in pages if p.page_id == page]
    if not matches:
        typer.echo(f"Page not found: {page}", err=True)
        raise typer.Exit(code=1)
    pipe = MantraPipeline(cfg)
    res = pipe.run_page(
        matches[0],
        lang=lang,
        system=system,
        out_dir=out,
        oracle_boxes=oracle_boxes,
        oracle_ja=oracle_ja,
    )
    typer.echo(f"Processed {res['page']} ({len(res['regions'])} regions) -> {out}")


@app.command()
def eval(
    stage: str = typer.Option(..., help="Stage to evaluate: detect | ocr | bubble | translate"),
    fold: int = typer.Option(-1, help="Fold index (0..4) or -1 for all folds."),
    systems: str = typer.Option("S1,S2,S3", help="Comma-separated translation systems for stage=translate."),
    lang: str = typer.Option("hi", help="Target language for stage=translate (hi or te)."),
    oracle_boxes: bool = typer.Option(False, help="Use ground-truth boxes (for ocr/bubble)."),
    oracle_ja: bool = typer.Option(True, help="Use ground-truth Japanese text (for translate)."),
    limit_pages: Optional[int] = typer.Option(None, help="Optional page cap for quick smoke runs."),
    config: str = typer.Option("configs/default.yaml", help="Path to config YAML."),
) -> None:
    """Evaluate a pipeline stage on a held-out book fold."""
    cfg = load_config(config)
    pages = load_dataset(cfg["paths"]["dataset"])
    folds_data = load_folds(cfg["paths"]["splits"])

    if stage == "translate":
        from mantraindic.eval.runner import evaluate_translation

        sys_list = [s.strip() for s in systems.split(",") if s.strip()]
        res = evaluate_translation(
            cfg,
            pages,
            systems=sys_list,
            lang=lang,
            fold_idx=fold,
            oracle_ja=oracle_ja,
        )
        typer.echo(json.dumps(res, indent=2, ensure_ascii=False))
        return

    fold_indices = list(range(len(folds_data["folds"]))) if fold < 0 else [fold]

    metrics_dir = Path(cfg["paths"]["outputs"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    for f_idx in fold_indices:
        f_obj = folds_data["folds"][f_idx]
        test_page_ids = set(f_obj["test_pages"])
        test_pages = [p for p in pages if p.page_id in test_page_ids]
        if limit_pages is not None:
            test_pages = test_pages[:limit_pages]

        if stage == "detect":
            det_cfg = cfg["detect"]
            detector = ComicTextDetectorWrapper(
                repo_dir=det_cfg["repo_dir"],
                weights_path=det_cfg["weights_path"],
                input_size=int(det_cfg.get("input_size", 1024)),
                conf_thresh=float(det_cfg.get("score_threshold", 0.3)),
            )
            iou_thr = float(cfg["eval"].get("iou_threshold", 0.5))
            tp = fp = fn = 0
            ious: list[float] = []
            ch_recalls: list[float] = []
            overlay_dir = Path(cfg["paths"]["outputs"]) / "overlays" / f"detect_fold_{f_idx}"
            overlay_dir.mkdir(parents=True, exist_ok=True)

            for p in test_pages:
                img_rgb = np.array(Image.open(p.image_path).convert("RGB"))
                preds, _ = load_or_run_detect(detector, p.page_id, img_rgb, cfg["paths"]["work"])
                pred_boxes = [r.box_xyxy for r in preds]
                gt_boxes = [r.box_xyxy for r in p.regions]
                pairs, un_p, un_g = match_boxes(pred_boxes, gt_boxes, iou_threshold=iou_thr)
                tp += len(pairs)
                fp += len(un_p)
                fn += len(un_g)
                ious.extend([val for _, _, val in pairs])
                ch_recalls.append(centre_hit_recall(pred_boxes, gt_boxes))

                # Save overlay (GT=green, Pred=red)
                vis = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                for gx0, gy0, gx1, gy1 in gt_boxes:
                    cv2.rectangle(vis, (gx0, gy0), (gx1, gy1), (0, 200, 0), 2)
                for px0, py0, px1, py1 in pred_boxes:
                    cv2.rectangle(vis, (px0, py0), (px1, py1), (0, 0, 220), 2)
                cv2.imwrite(str(overlay_dir / f"{p.page_id.replace(':', '_')}.jpg"), vis)

            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            summary = {
                "fold": f_idx,
                "test_book": f_obj["test_book"],
                "pages": len(test_pages),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "mean_matched_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
                "mean_centre_hit_recall": round(float(np.mean(ch_recalls)) if ch_recalls else 0.0, 4),
            }
            out_json = metrics_dir / f"detect_{f_idx}.json"
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            typer.echo(f"[detect fold {f_idx}] {summary}")

        elif stage == "ocr":
            ocr_cfg = cfg["ocr"]
            mocr = MangaOcrWrapper(
                pad_ratio=float(ocr_cfg.get("pad_ratio", 0.04)),
                min_ink_ratio=float(ocr_cfg.get("min_ink_ratio", 0.01)),
            )
            rows = []
            preds_list: list[str] = []
            refs_list: list[str] = []
            exact = 0
            for p in test_pages:
                img_rgb = np.array(Image.open(p.image_path).convert("RGB"))
                for r in p.regions:
                    res = mocr.read_region(img_rgb, r.box_xyxy)
                    np_s = normalize_ja(res.text_ja)
                    nr_s = normalize_ja(r.text_ja)
                    if nr_s:
                        preds_list.append(res.text_ja)
                        refs_list.append(r.text_ja)
                        if np_s == nr_s:
                            exact += 1
                    rows.append(
                        {
                            "region_id": r.region_id,
                            "ink_ratio": round(res.ink_ratio, 4),
                            "skipped": res.skipped,
                            "pred_ja": res.text_ja,
                            "gt_ja": r.text_ja,
                        }
                    )
            cer = compute_cer(preds_list, refs_list)
            exact_rate = exact / len(refs_list) if refs_list else 0.0
            out_csv = metrics_dir / f"ocr_{f_idx}.csv"
            with out_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f, fieldnames=["region_id", "ink_ratio", "skipped", "pred_ja", "gt_ja"]
                )
                w.writeheader()
                w.writerows(rows)
            typer.echo(
                f"[ocr fold {f_idx}] regions={len(refs_list)}, cer={cer:.4f}, exact={exact_rate:.4f} -> {out_csv}"
            )

        elif stage == "bubble":
            b_cfg = cfg["bubble"]
            ok_count = 0
            total = 0
            for p in test_pages:
                img_rgb = np.array(Image.open(p.image_path).convert("RGB"))
                for r in p.regions:
                    interior = estimate_bubble_interior(
                        img_rgb,
                        r.box_xyxy,
                        bright_threshold=int(b_cfg.get("bright_threshold", 200)),
                        safety_margin_ratio=float(b_cfg.get("safety_margin_ratio", 0.06)),
                        free_text_expand_ratio=float(b_cfg.get("free_text_expand_ratio", 0.25)),
                    )
                    if bubble_proxy_ok(interior.fit_rect, r.box_xyxy):
                        ok_count += 1
                    total += 1
            rate = ok_count / total if total else 0.0
            typer.echo(f"[bubble fold {f_idx}] proxy_ok={ok_count}/{total} ({rate:.4f})")

        else:
            typer.echo(f"Unknown stage: {stage}", err=True)
            raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
