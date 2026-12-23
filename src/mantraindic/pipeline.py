"""Stage 7: End-to-end one-page pipeline with oracle modes and JSON/PNG outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from mantraindic.bubble import BubbleInterior, estimate_bubble_interior
from mantraindic.data import PageRecord
from mantraindic.detect import ComicTextDetectorWrapper, DetectedRegion, load_or_run_detect
from mantraindic.erase import erase_region
from mantraindic.ocr import MangaOcrWrapper
from mantraindic.translate.indictrans import IndicTransTranslator
from mantraindic.translate.llm import LlmTranslator
from mantraindic.translate.select import select_candidate
from mantraindic.typeset import Renderer, create_renderer


def _is_punctuation_or_empty(text: str) -> bool:
    """True if text contains no Japanese/Latin letters (e.g., '...', '！？')."""
    import regex

    return not bool(regex.search(r"[\p{L}\p{N}]", text or ""))


def _is_sfx_suspected(text_ja: str, interior_kind: str) -> bool:
    """Simple heuristic for suspected SFX: short katakana-only text outside bubbles."""
    import regex

    t = (text_ja or "").strip()
    if not t or interior_kind == "bubble":
        return False
    return bool(regex.fullmatch(r"[\p{Katakana}ー・！？!?]{1,8}", t))


class MantraPipeline:
    """Configurable end-to-end manga translation & typesetting pipeline."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        paths = cfg["paths"]
        det_cfg = cfg["detect"]
        ocr_cfg = cfg["ocr"]
        tr_cfg = cfg["translate"]
        ts_cfg = cfg["typeset"]

        self.detector = ComicTextDetectorWrapper(
            repo_dir=det_cfg["repo_dir"],
            weights_path=det_cfg["weights_path"],
            input_size=int(det_cfg.get("input_size", 1024)),
            conf_thresh=float(det_cfg.get("score_threshold", 0.3)),
        )
        self.ocr = MangaOcrWrapper(
            pad_ratio=float(ocr_cfg.get("pad_ratio", 0.04)),
            min_ink_ratio=float(ocr_cfg.get("min_ink_ratio", 0.01)),
        )
        self.indictrans = IndicTransTranslator(
            model_name=tr_cfg.get("indictrans_model", "ai4bharat/indictrans2-en-indic-dist-200M")
        )
        self.llm = LlmTranslator(
            model_name=tr_cfg.get("llm_model", "gemini-2.5-flash"),
            characters_path=paths.get("characters", "configs/characters.yaml"),
        )
        self.renderer: Renderer = create_renderer(
            fonts_dir=paths["fonts"],
            font_map=ts_cfg["fonts"],
            backend=ts_cfg.get("backend", "auto"),
        )

    def run_page(
        self,
        page: PageRecord,
        lang: str = "hi",
        system: str = "S1",
        out_dir: str | Path | None = None,
        oracle_boxes: bool = False,
        oracle_ja: bool = False,
        oracle_en: bool = False,
    ) -> dict[str, Any]:
        """Run the full pipeline on one PageRecord and optionally save PNG + JSON."""
        image_pil = Image.open(page.image_path).convert("RGB")
        image_rgb = np.array(image_pil)
        work_dir = self.cfg["paths"].get("work", "data/work")

        # Empty page handling (Section 14)
        if oracle_boxes and not page.regions:
            result = {
                "page": page.page_id,
                "lang": lang,
                "system": system,
                "oracle_boxes": oracle_boxes,
                "regions": [],
            }
            if out_dir is not None:
                self._save_page_outputs(image_pil, result, Path(out_dir), lang)
            return result

        # Stage 1: Detect
        t0 = time.perf_counter()
        if oracle_boxes:
            det_regions = [
                DetectedRegion(box_xyxy=r.box_xyxy, score=1.0, mask=None)
                for r in page.regions
            ]
        else:
            det_regions, _mask = load_or_run_detect(
                self.detector, page.page_id, image_rgb, work_dir
            )
        detect_ms = round((time.perf_counter() - t0) * 1000, 2)

        if not det_regions:
            result = {
                "page": page.page_id,
                "lang": lang,
                "system": system,
                "oracle_boxes": oracle_boxes,
                "regions": [],
            }
            if out_dir is not None:
                self._save_page_outputs(image_pil, result, Path(out_dir), lang)
            return result

        # Stage 2 & 3: Bubble interior + OCR
        b_cfg = self.cfg["bubble"]
        interiors: list[BubbleInterior] = []
        ocr_texts: list[str] = []
        ocr_times: list[float] = []
        for idx, reg in enumerate(det_regions):
            sibling_boxes = [r.box_xyxy for j, r in enumerate(det_regions) if j != idx]
            interior = estimate_bubble_interior(
                image_rgb,
                reg.box_xyxy,
                text_mask=reg.mask,
                bright_threshold=int(b_cfg.get("bright_threshold", 200)),
                safety_margin_ratio=float(b_cfg.get("safety_margin_ratio", 0.06)),
                free_text_expand_ratio=float(b_cfg.get("free_text_expand_ratio", 0.25)),
                exclude_boxes=sibling_boxes,
            )
            interiors.append(interior)

            t_ocr0 = time.perf_counter()
            if oracle_ja and idx < len(page.regions):
                ocr_texts.append(page.regions[idx].text_ja)
            else:
                ocr_res = self.ocr.read_region(image_rgb, reg.box_xyxy)
                ocr_texts.append(ocr_res.text_ja)
            ocr_times.append(round((time.perf_counter() - t_ocr0) * 1000, 2))

        # Stage 4: Translate
        tr_cfg = self.cfg["translate"]
        ts_cfg = self.cfg["typeset"]
        n_best = int(tr_cfg.get("n_best", 5))
        ctx_prev = int(tr_cfg.get("context_prev", 3))
        ctx_next = int(tr_cfg.get("context_next", 1))
        min_px = int(ts_cfg.get("min_font_px", 11))
        max_px = int(ts_cfg.get("max_font_px", 40))
        lh = float(ts_cfg.get("line_height", {}).get(lang, 1.45))

        erased_rgb = image_rgb.copy()
        region_outputs: list[dict[str, Any]] = []
        rendered_layers: list[tuple[tuple[int, int, int, int], Image.Image]] = []

        # Batch-prepare S1/S3 English inputs so IndicTrans2 runs once per page instead of per region
        en_inputs: list[str] = [""] * len(det_regions)
        region_candidates: list[list[str]] = [[] for _ in det_regions]
        region_failure_codes: list[list[str]] = [[] for _ in det_regions]
        translate_times: list[float] = [0.0] * len(det_regions)

        for idx, (reg, interior, text_ja) in enumerate(
            zip(det_regions, interiors, ocr_texts)
        ):
            reg_id = (
                page.regions[idx].region_id
                if oracle_boxes and idx < len(page.regions)
                else f"{page.page_id}:det_{idx:03d}"
            )
            gt_en = (
                page.regions[idx].text_en
                if oracle_boxes and idx < len(page.regions)
                else ""
            )
            t_tr0 = time.perf_counter()
            if _is_punctuation_or_empty(text_ja) and not (system == "S3" or oracle_en):
                region_candidates[idx] = [text_ja] if text_ja else []
            elif _is_sfx_suspected(text_ja, interior.kind) and not tr_cfg.get("translate_sfx", False):
                region_failure_codes[idx].append("sfx_suspected")
            elif system == "S3" or oracle_en:
                en_inputs[idx] = gt_en or (page.regions[idx].text_en if idx < len(page.regions) else "")
            elif system == "S1":
                prev_lines = ocr_texts[max(0, idx - ctx_prev) : idx]
                next_lines = ocr_texts[idx + 1 : idx + 1 + ctx_next]
                if self.llm.available:
                    en_cands, _notes = self.llm.translate_ja_to_en(
                        reg_id, page.book_title, text_ja, prev_lines, next_lines, n_best=1
                    )
                    en_inputs[idx] = en_cands[0] if en_cands else gt_en
                else:
                    en_inputs[idx] = gt_en
            elif system == "S2":
                prev_lines = ocr_texts[max(0, idx - ctx_prev) : idx]
                next_lines = ocr_texts[idx + 1 : idx + 1 + ctx_next]
                if self.llm.available:
                    fw = max(1, interior.fit_rect[2] - interior.fit_rect[0])
                    fh = max(1, interior.fit_rect[3] - interior.fit_rect[1])
                    words_hint = 4 if (fw < 75 or fw * fh < 6000) else 12
                    region_candidates[idx], _notes = self.llm.translate_ja_to_indic(
                        reg_id,
                        page.book_title,
                        text_ja,
                        tgt_lang=lang,
                        context_prev=prev_lines,
                        context_next=next_lines,
                        n_best=n_best,
                        max_words_hint=words_hint,
                    )
            else:
                raise ValueError(f"Unknown translation system: {system}")
            translate_times[idx] = round((time.perf_counter() - t_tr0) * 1000, 2)

        # Run batched IndicTrans2 for all non-empty en_inputs
        batch_idxs = [i for i, s in enumerate(en_inputs) if s.strip()]
        if batch_idxs:
            t_it0 = time.perf_counter()
            batch_cands = self.indictrans.translate_nbest(
                [en_inputs[i] for i in batch_idxs], tgt_lang=lang, n_best=n_best
            )
            it_ms_per_reg = round((time.perf_counter() - t_it0) * 1000 / len(batch_idxs), 2)
            for i, cands in zip(batch_idxs, batch_cands):
                region_candidates[i] = cands
                translate_times[i] = round(translate_times[i] + it_ms_per_reg, 2)

        for idx, (reg, interior, text_ja) in enumerate(
            zip(det_regions, interiors, ocr_texts)
        ):
            reg_id = (
                page.regions[idx].region_id
                if oracle_boxes and idx < len(page.regions)
                else f"{page.page_id}:det_{idx:03d}"
            )
            text_en_used = en_inputs[idx]
            candidates = region_candidates[idx]
            failure_codes = region_failure_codes[idx]
            translate_ms = translate_times[idx]

            # Stage 5 & 6: Erase + Typeset (skip if SFX left original or no text)
            t_ts0 = time.perf_counter()
            if candidates:
                sel = select_candidate(
                    candidates,
                    lang=lang,
                    fit_rect=interior.fit_rect,
                    renderer=self.renderer,
                    min_font_px=min_px,
                    max_font_px=max_px,
                    line_height=lh,
                )
                erased_rgb = erase_region(
                    erased_rgb,
                    reg.box_xyxy,
                    interior,
                    text_mask=reg.mask,
                    bright_threshold=int(b_cfg.get("bright_threshold", 200)),
                )
                fw = interior.fit_rect[2] - interior.fit_rect[0]
                fh = interior.fit_rect[3] - interior.fit_rect[1]
                layer = self.renderer.draw(
                    sel.fit.layout,
                    lang=lang,
                    box_width=fw,
                    box_height=fh,
                    line_height=lh,
                    outline=(interior.kind == "free_text"),
                )
                rendered_layers.append((interior.fit_rect, layer))
                text_target = sel.text
                chosen_rank = sel.chosen_rank
                font_px = sel.fit.font_px
                overflow = sel.fit.overflow
                if overflow:
                    failure_codes.append("F1")
            else:
                text_target = ""
                chosen_rank = -1
                font_px = 0
                overflow = False

            typeset_ms = round((time.perf_counter() - t_ts0) * 1000, 2)

            region_outputs.append(
                {
                    "region_id": reg_id,
                    "box": list(reg.box_xyxy),
                    "fit_rect": list(interior.fit_rect),
                    "interior_kind": interior.kind,
                    "text_ja": text_ja,
                    "text_en": text_en_used,
                    "text_target": text_target,
                    "candidates": candidates,
                    "chosen_rank": chosen_rank,
                    "font_px": font_px,
                    "overflow": overflow,
                    "failure_codes": failure_codes,
                    "timings_ms": {
                        "detect": round(detect_ms / max(1, len(det_regions)), 2),
                        "ocr": ocr_times[idx],
                        "translate": translate_ms,
                        "typeset": typeset_ms,
                    },
                }
            )

        composed = Image.fromarray(erased_rgb).convert("RGBA")
        for fit_rect, layer in rendered_layers:
            fx0, fy0, fx1, fy1 = fit_rect
            cx = (fx0 + fx1) // 2
            cy = (fy0 + fy1) // 2
            dest_x = max(0, min(composed.width - layer.width, cx - layer.width // 2))
            dest_y = max(0, min(composed.height - layer.height, cy - layer.height // 2))
            composed.alpha_composite(layer, dest=(dest_x, dest_y))

        result = {
            "page": page.page_id,
            "lang": lang,
            "system": system,
            "oracle_boxes": oracle_boxes,
            "regions": region_outputs,
        }
        if out_dir is not None:
            self._save_page_outputs(composed.convert("RGB"), result, Path(out_dir), lang)
        return result

    @staticmethod
    def _save_page_outputs(
        image: Image.Image, result: dict[str, Any], out_dir: Path, lang: str
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_page = result["page"].replace(":", "_")
        img_out = out_dir / f"{safe_page}_{lang}.png"
        json_out = out_dir / f"{safe_page}_{lang}.json"
        image.save(img_out)
        with json_out.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
