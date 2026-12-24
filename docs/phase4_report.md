# MantraIndic — Phase 4 Final Evaluation & Demo Report

**Repository:** `saiksriramo-eng/MANTRA-EVAL`  
**Dataset:** OpenMantra (`5` books, `214` pages, `1,592` text regions; `225` gold HI/TE dialogue regions)  
**Target Languages:** Hindi (`hi`, Devanagari) & Telugu (`te`, Telugu)

---

## 1. Executive Summary

We built and evaluated an end-to-end Japanese-to-Indic manga translation and typesetting pipeline (**MantraIndic**), moving from Phase 2 baseline system selection through Phase 3 error-driven engineering and full non-oracle validation:

- **Selected Production System (`S2`):** Direct `JA -> Indic` translation (`gemini-3.5-flash-lite`) with `3` previous / `1` next context lines, per-book character glossaries (`configs/characters.yaml`), script-purity filtering, and fit-aware `n_best=5` candidate selection.
- **Bubble Fit Breakthrough:** Fixed over-erosion and text-mask halo splitting in `src/mantraindic/bubble.py` (Phase 3: `63.50%` → `90.17%`), then added screentone/open-leak `free_text` detection, panel-border clamping, and merged-bubble Voronoi separation (Phase 4 `Exp 7`: **`95.82%`** across all `1,592` gold regions).
- **Full 214-Page GPU Detection & Artwork-Safe Erasure:** Integrated Colab T4 GPU detection across all `214/214` OpenMantra pages (`IoU >= 0.1` F1 = **`0.9778`**, 5-fold macro `centre_hit_recall = 0.9859`) and eliminated background artwork blurring on textured skies, character faces, and sleeves.
- **Zero-Overflow Translation Fit (225 Gold Regions):**
  - **Hindi (`S2`):** `96.00%` (`19.0 px`) → **`100.00%`** (`23.0 px` oracle / `24.0 px` non-oracle OCR).
  - **Telugu (`S2`):** `88.89%` (`15.0 px`) → **`100.00%`** (`19.0 px` oracle) / **`99.56%`** (`18.0 px` non-oracle OCR).
- **Cross-Book End-to-End Demo (`outputs/phase4_demo/`):** Rendered 10 full non-oracle pages (`5` books × `2` languages, `80` regions total) with **`0` overflows (`100.0%` fit)** and **`0` foreign-script leaks**.

---

## 2. System Comparison & Selection (`S1` vs `S2` vs `S3`)

- **`S1` (`JA -> EN LLM -> IndicTrans2`):** Two-stage pivot translation.
- **`S2` (`JA -> Indic Direct LLM`):** Context- and glossary-aware direct translation.
- **`S3` (`Oracle EN -> IndicTrans2`):** Diagnostic upper bound using ground-truth dataset English (unavailable at inference time).

### Phase 2 Blind Human Evaluation (120 Rated Samples per Language)

| System | Lang | Adequacy (1–5) | Fluency (1–5) | Register OK | Natural in Bubble |
| --- | --- | ---: | ---: | ---: | ---: |
| `S1` | `hi` | **4.14** | 3.95 | 97.7% (`42/43`) | 81.4% (`35/43`) |
| **`S2`** | `hi` | 4.11 | **4.13** | **100.0%** (`38/38`) | **92.1%** (`35/38`) |
| `S3` (oracle EN) | `hi` | 3.97 | 4.13 | 97.4% (`38/39`) | 89.7% (`35/39`) |
| `S1` | `te` | 3.86 | 3.77 | 90.7% (`39/43`) | 81.4% (`35/43`) |
| **`S2`** | `te` | 3.89 | **4.00** | 94.7% (`36/38`) | 86.8% (`33/38`) |
| `S3` (oracle EN) | `te` | **4.18** | **4.13** | **94.9%** (`37/39`) | **92.3%** (`36/39`) |

**Decision:** Selected **`S2`** as the primary end-to-end system—it led `S1` on fluency, register accuracy, bubble naturalness, fit rate, and Hindi chrF++ (`p = 0.995` on final paired bootstrap).

---

## 3. Phase 3 Iterative Ablations (`S2`, 225 Gold Regions)

| Stage / Experiment | Bubble `proxy_ok` | HI Fit (`Med px`) | HI chrF++ (Corpus / Macro) | TE Fit (`Med px`) | TE chrF++ (Corpus / Macro) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Phase 2 Baseline** | 63.50% | 96.00% (`19.0`) | 27.810 / 27.559 | 88.89% (`15.0`) | 27.666 / 27.580 |
| **Exp 1:** Margin cap `<= 10px` + peak seed | 75.52% | 98.22% (`20.0`) | 28.386 / 28.079 | 92.44% (`16.0`) | 28.429 / 28.264 |
| **Exp 2:** `9x9` morph close + `3.0x` growth | 80.06% | 99.56% (`22.0`) | 28.787 / 28.494 | 94.22% (`17.0`) | 28.558 / 28.329 |
| **Exp 3:** Script-purity guard + retry | 80.06% | 99.56% (`22.0`) | **28.852 / 28.565** | 94.67% (`17.0`) | 29.373 / 29.133 |
| **Exp 4:** Mask `9x9` close + box-scaled `<= 6px` | **90.17%** | **100.00%** (`23.0`) | 28.647 / 28.371 | 98.67% (`18.0`) | **29.596 / 29.383** |
| **Exp 5:** `n_best=5` + adaptive `words_hint=4` | **90.17%** | **100.00%** (`23.0`) | 28.647 / 28.371 | **100.00%** (`19.0`) | 29.588 / 29.377 |
| **Final Non-Oracle (`--no-oracle-ja`)** | **90.17%** | **100.00%** (`24.0`) | 27.860 / 27.567 | **99.56%** (`18.0`) | 28.379 / 28.065 |

---

## 4. Upstream Non-Oracle Stage Evaluations (5 Book-Level Folds)

### Text Detection (`ComicTextDetector`, Full `214`-Page Corpus on Colab T4 GPU, `input_size=1024`)

- **Strict (`IoU >= 0.5`):** `P = 0.4486`, `R = 0.4523`, `F1 = 0.4504` (`TP=720, FP=885, FN=872`)
- **Relaxed (`IoU >= 0.3`):** `P = 0.7745`, `R = 0.7808`, `F1 = 0.7776` (`TP=1243, FP=362, FN=349`)
- **Region Localization (`IoU >= 0.1`):** `P = 0.9738`, `R = 0.9818`, `F1 = 0.9778` (`TP=1563, FP=42, FN=29`)
- **Macro 5-Fold Means:** `centre_hit_recall = 0.9859`, `matched_iou = 0.6302`
- **Per-Fold `mean_centre_hit_recall` (`IoU >= 0.5 F1`):**
  - Fold 0 (`balloon_dream`, `38` pages): `0.9814` (`F1=0.5737`, `TP=179, FP=131, FN=135`)
  - Fold 1 (`boureisougi`, `36` pages): `0.9751` (`F1=0.3066`, `TP=84, FP=190, FN=190`)
  - Fold 2 (`rasetugari`, `54` pages): `0.9862` (`F1=0.3333`, `TP=121, FP=246, FN=238`)
  - Fold 3 (`tencho_isoro`, `40` pages): `0.9897` (`F1=0.4216`, `TP=133, FP=187, FN=178`)
  - Fold 4 (`tojime_no_siora`, `46` pages): `0.9969` (`F1=0.6078`, `TP=203, FP=131, FN=131`)

### Japanese OCR (`MangaOcr`, All `1,586` Non-Empty Regions Across 5 Folds)

| Fold | Book | Regions | CER | Normalized Exact Match |
| --- | --- | ---: | ---: | ---: |
| 0 | `balloon_dream` | 314 | 0.0247 | `271/314` (`86.31%`) |
| 1 | `boureisougi` | 273 | 0.0285 | `248/273` (`90.84%`) |
| 2 | `rasetugari` | 358 | 0.0495 | `284/358` (`79.33%`) |
| 3 | `tencho_isoro` | 308 | 0.0225 | `272/308` (`88.31%`) |
| 4 | `tojime_no_siora` | 333 | 0.0196 | `296/333` (`88.89%`) |
| **Total** | **All 5 Books** | **1,586** | **0.0285** | **`1,371/1,586` (`86.44%`)** |

---

## 5. Key Failure Modes Uncovered & Fixed

1. **Over-Erosion in Leaked Bubbles:** `safety_margin_ratio * min(bw_px, bh_px)` eroded up to `50` px per side when bubbles had open borders (`100%` of initial 25 Telugu overflows had `fit_rect < gt_box`). Fixed by scaling to box size and capping at `6.0` px.
2. **Mask Halo Splitting (`oracle_boxes=False`):** Passing `ComicTextDetector` `text_mask` skipped `MORPH_CLOSE`, letting 1–2 px anti-aliased halos cleave bubbles in half (`39x210` → `46x38` px). Fixed by always applying `9x9` morphological closing inside `box_xyxy`.
3. **Gradient-Sky Blotches (`src/mantraindic/erase.py`):** Median-fill threshold `std < 25.0` painted flat gray patches onto gradient skies; lowering it to `std < 8.0` routes gradients cleanly to Telea inpainting.
4. **Mixed-Script LLM Hallucinations:** `gemini-3.5-flash-lite` occasionally emitted foreign tokens (Hebrew, CJK, Hangul, Sinhala, Arabic, stray Latin) inside HI/TE candidates. Fixed via `is_target_script_pure` filtering, prompt rules, and retry enforcement.
5. **Narrow Vertical Bubbles:** Japanese vertical strips (`45–60` px wide) force single long Telugu compound words to overflow horizontally. Unlocking `n_best = 5` and passing `max_words_hint = 4` for compact bubbles reduced overflows to `0` (oracle) and `1/225` (non-oracle TE).
6. **Artwork Blurring & Open-Bubble Leaks (`src/mantraindic/bubble.py`, `erase.py`, `pipeline.py`):** Global `stroke_mask` subtraction + `7×7` dilation over `text_mask` erased adjacent drawing lines (eyes, hair, sleeves, launch towers), and leaked open/textured backgrounds misclassified `free_text` as `bubble` (losing white stroke halos and smearing large areas). Fixed via non-flat/screentone `free_text` classification, post-fill leak rejection (`filled_area`), merged-bubble Voronoi separation (`exclude_boxes`), panel-border clamping, and tight (`1 px` + white-halo-only) screentone-preserving inpainting (`bubble_proxy_ok` rose `90.11% -> 95.82%`).

---

## 6. Cross-Book End-to-End Verification (`outputs/e2e_non_oracle/` & `outputs/presentation/`)

### Balanced 25-Page Non-Oracle Benchmark (`5` Pages × `5` Books, `196` Detected Regions)

Full end-to-end `S2` evaluation (`oracle_boxes=False`, `oracle_ja=False`) after Task 1 erasure & pinch fixes:

| Language | Pages | Detected Regions | Fit Rate | Script-Pure Rate | Median Font | Mean OCR / Translate / Typeset |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Hindi (`hi`)** | 25 | 196 | **99.49%** (`195/196`) | **100.00%** (`196/196`) | **21.0 px** | `1.13 s` / `6.68 s` / `0.44 s` |
| **Telugu (`te`)** | 25 | 196 | **98.47%** (`193/196`) | **100.00%** (`196/196`) | **17.0 px** | `1.18 s` / `4.99 s` / `0.37 s` |

*(Sole non-fit / non-pure item in Hindi was untranslated punctuation `．．．．．．` on `tojime_no_siora:005:det_007` — `195/195` (`100%`) of translated Hindi dialogue fit cleanly.)*

### Detector CPU Latency Benchmark (`input_size=640` vs `1024`, 5 Books)

| `input_size` | Warm CPU Time / Page | `centre_hit` | `F1 @ 0.5` | `F1 @ 0.3` | `F1 @ 0.1` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1024` (cached/warm) | `349.68 s` (`242.09 s` cold call) | 0.9750 | 0.5550 | 0.7667 | **0.9867** |
| **`640` (live CPU)** | **`78.99 s`** (**`4.43×` speedup**) | **0.9750** | **0.5554** | **0.8079** | 0.9749 |

Set `detect.live_cpu_input_size: 640` in `configs/default.yaml` for live CPU uploads in `mantraindic demo`, and added `scripts/run_full_detect_gpu.py` for full 214-page GPU detection.

### Post-Fix Spot-Check & Presentation Strips (`outputs/eval/post_fix_spotcheck_*.csv`, `outputs/presentation/`)

Matched Phase 2 blind-rated `S2` rows against final Phase 3/4 outputs (`61` HI / `62` TE matched):
- **Hindi:** `6/61` outputs changed (wider bubble fits restored full translations on low-adequacy items like `balloon_dream:004:006`, `balloon_dream:036:008`, and `balloon_dream:001:005`).
- **Telugu:** `8/62` outputs changed (eliminated the broken Sinhala script leak on `balloon_dream:009:007` and restored full phrasing on `balloon_dream:004:006` and `boureisougi:024:000`).
- Saved 6 three-panel comparison strips (`Original JA | Hindi S2 | Telugu S2`) in `outputs/presentation/`.

---

## 7. Remaining Limitations & Recommendations

- **CPU Throughput (Resolved for OpenMantra):** Full `214`-page OpenMantra detection was completed on Colab T4 GPU via `scripts/run_full_detect_gpu.py` and cached in `data/work/detect/` for instant Live Studio demo runs; only custom user-uploaded pages run live CPU detection (~79 s/page at `input_size=640`).
- **IndicTrans2 Access:** `ai4bharat/indictrans2-en-indic-dist-200M` requires an accepted Hugging Face model license + `HF_TOKEN` for local inference.
