# MantraIndic — Phase 4 Final Evaluation & Demo Report

**Repository:** `saiksriramo-eng/MANTRA-EVAL`  
**Dataset:** OpenMantra (`5` books, `214` pages, `1,592` text regions; `225` gold HI/TE dialogue regions)  
**Target Languages:** Hindi (`hi`, Devanagari) & Telugu (`te`, Telugu)

---

## 1. Executive Summary

We built and evaluated an end-to-end Japanese-to-Indic manga translation and typesetting pipeline (**MantraIndic**), moving from Phase 2 baseline system selection through Phase 3 error-driven engineering and full non-oracle validation:

- **Selected Production System (`S2`):** Direct `JA -> Indic` translation (`gemini-3.5-flash-lite`) with `3` previous / `1` next context lines, per-book character glossaries (`configs/characters.yaml`), script-purity filtering, and fit-aware `n_best=5` candidate selection.
- **Bubble Fit Breakthrough:** Fixed over-erosion and text-mask halo splitting in `src/mantraindic/bubble.py`, raising 5-fold bubble `proxy_ok` from **`63.50%` → `90.17%`** (+26.67 pts).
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

### Text Detection (`ComicTextDetector`, `45` Cached Pages: `25` Fold 0, `5` Each Folds 1–4)

- **Strict (`IoU >= 0.5`):** `P = 0.5352`, `R = 0.5339`, `F1 = 0.5346` (`TP=205, FP=178, FN=179`)
- **Relaxed (`IoU >= 0.3`):** `P = 0.8198`, `R = 0.8177`, `F1 = 0.8188` (`TP=314, FP=69, FN=70`)
- **Region Localization (`IoU >= 0.1`):** `P = 0.9765`, `R = 0.9740`, `F1 = 0.9752` (`TP=374, FP=9, FN=10`)
- **Per-Fold `mean_centre_hit_recall`:** `0.9767` (`balloon_dream`), `0.9136` (`boureisougi`), `0.9750` (`rasetugari`), `1.0000` (`tencho_isoro`), `1.0000` (`tojime_no_siora`).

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

---

## 6. Cross-Book End-to-End Demo Verification (`outputs/phase4_demo/`)

Full non-oracle `S2` runs (`oracle_boxes=False`, `oracle_ja=False`) across one multi-bubble page per book (`hi` + `te`, `80` regions total):

| Page | Book | Regions / Lang | HI Overflows (Fonts px) | TE Overflows (Fonts px) | Script Leaks |
| --- | --- | ---: | --- | --- | ---: |
| `balloon_dream:002` | `balloon_dream` | 5 | `0` (`40,40,30,18,17`) | `0` (`27,37,25,14,12`) | `0` |
| `boureisougi:002` | `boureisougi` | 8 | `0` (`29,23,18,22,15,25,15,16`) | `0` (`20,16,14,19,14,14,13,13`) | `0` |
| `rasetugari:002` | `rasetugari` | 7 | `0` (`34,18,30,25,22,15,21`) | `0` (`26,18,14,16,18,14,20`) | `0` |
| `tencho_isoro:002` | `tencho_isoro` | 8 | `0` (`25,36,14,25,21,15,22,40`) | `0` (`24,25,14,19,17,12,19,26`) | `0` |
| `tojime_no_siora:003` | `tojime_no_siora` | 12 | `0` (`22..40`) | `0` (`14..40`) | `0` |

---

## 7. Remaining Limitations & Recommendations

- **CPU Throughput:** `ComicTextDetector` (`input_size=1024`) takes ~98 s/page on CPU without an NVIDIA GPU; batch full-corpus detection should run on Colab/Kaggle GPU (`device="cuda"`).
- **Tight Vertical Clipping:** When `ComicTextDetector` clips a leading punctuation/prolonged dash (e.g., `ー` above a vertical strip), the unboxed pixel remains outside `box_xyxy`. Dilating detected `free_text` boxes vertically by a few pixels before erasing would catch detached vertical dashes.
- **IndicTrans2 Access:** `ai4bharat/indictrans2-en-indic-dist-200M` requires an accepted Hugging Face model license + `HF_TOKEN` for local inference.
