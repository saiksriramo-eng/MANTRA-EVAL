# Architecture & Verification Decisions
Every verified fact, version pin, dataset observation, and design choice is logged here with its source and date.

---

## 2026-12-16 — Phase 0 Initialization

- **Python:** `.venv` uses Python 3.11.9 (satisfies `manga-ocr` 3.9+ requirement and avoids Microsoft Store DLL issue).
- **Hardware:** Local machine has no NVIDIA GPU (`nvidia-smi` not found). Inference runs on CPU (per `BUILD_SPEC.md` §6.3, CPU is sufficient for `indictrans2-en-indic-dist-200M`; Tracks A and B and 1B model use Colab/Kaggle).
- **OpenMantra Dataset (`data/raw/open-mantra-dataset`):**
  - Annotation filename present: `annotation.json` (README refers to `annotations.json`; loader accepts either).
  - Structure: 5 books, 214 pages, 1,592 text regions total:
    - `tojime_no_siora`: 46 pages, 334 regions
    - `balloon_dream`: 38 pages, 314 regions
    - `tencho_isoro`: 40 pages, 311 regions
    - `boureisougi`: 36 pages, 274 regions
    - `rasetugari`: 54 pages, 359 regions
  - Page keys: `['page_index', 'image_paths', 'frame', 'text']`.
  - Text keys: `['x', 'y', 'w', 'h', 'text_ja', 'text_en', 'text_zh']`.
  - Integrity check: 0 missing `ja` images; 6 regions have empty `text_ja`; 5 pages have 0 text regions (`text: []`).
- **Detector (`third_party/comic-text-detector`):**
  - Cloned unmodified (GPL-3.0) from `https://github.com/dmMaze/comic-text-detector`.
  - `README.md` specifies downloading weights from `https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.2.1`.
  - Verified release assets: `comictextdetector.pt` and `comictextdetector.pt.onnx`. Downloaded `comictextdetector.pt` to `third_party/comic-text-detector/data/comictextdetector.pt`.
  - `inference.py` defines `TextDetector(model_path, input_size=1024, device='cpu', ...)` expecting BGR images (`bgr2rgb=True` internally) and returning `(mask, mask_refined, blk_list)`.
- **Fonts (`assets/fonts/`):**
  - Downloaded `NotoSansDevanagari-Regular.ttf`, `NotoSansTelugu-Regular.ttf`, `NotoSans-Regular.ttf`, and `OFL.txt` (SIL Open Font License 1.1) from `github.com/notofonts`.
- **LLM Model (`google-genai`):**
  - `test_api.py` in workspace uses `google-genai` 3.8.0. Default model in `configs/default.yaml` set to `gemini-2.5-flash` (configurable via YAML).
- **Windows Environment & Dependency Pins:**
  - `setuptools<81` (`80.10.2`) pinned because `comic-text-detector/utils/yolov5_utils.py` imports `pkg_resources`, which was removed in `setuptools>=81`.
  - `wandb` and `torchsummary` installed for `comic-text-detector`.
  - `Pillow` (`13.0.0`) on Windows lacks `libraqm` (`PIL.features.check("raqm") == False`), so `typeset.backend: auto` selects `PlaywrightBrowserRenderer` (`channel="chromium"`, Chromium `160.0.8195.19`).
  - `IndicTransToolkit` (`1.1.1`) uses a Cython extension (`processor.pyx`) that requires MSVC Build Tools on Windows; extracted pure-Python `IndicProcessor` from `IndicTransToolkit` commit `399b3fe~1` into `src/mantraindic/translate/_indic_processor.py` with `sacremoses` and `indic-nlp-library-itt` installed.
  - **IndicTrans2 & Windows:**
  - `ai4bharat/indictrans2-en-indic-dist-200M` on Hugging Face is gated (HTTP 401 without `HF_TOKEN` and accepted model license).

---

## 2026-12-21 — Phase 3 System Selection & Pipeline Improvements

- **Primary Translation System (`S2`):** Selected `S2` (Direct `JA -> Indic` via `gemini-3.5-flash-lite` with `3` prev / `1` next context + `configs/characters.yaml` glossary + fit-aware selection) over `S1` (`JA -> EN -> IndicTrans2`) and `S3` (oracle `EN -> IndicTrans2`, upper-bound diagnostic only). `S2` led on Phase 2 blind human ratings (HI: fluency `4.13`, register `100%`, natural `92.1%`; TE: fluency `4.00`, register `94.7%`, natural `86.8%`) and beat `S1` on fit rate and chrF++.
- **Bubble Interior Estimation (`src/mantraindic/bubble.py`):** Capped `margin_px` at `10.0` px (previously `0.06 * min(bw_px, bh_px)` over-eroded up to `50` px when bubbles leaked into large bright regions), added max-distance-transform peak seeding inside `box_xyxy`, increased `MORPH_CLOSE` kernel from `5x5` to `9x9`, and relaxed `_grow_fit_rect` asymmetry limit from `1.35x` to `3.0x`. Raised 5-fold `bubble` `proxy_ok` mean from `63.50%` to `80.06%`.
- **Script-Purity Guard (`src/mantraindic/translate/select.py`, `llm.py`, `configs/prompts/ja_to_indic.txt`):** Added `is_target_script_pure` filtering and single-retry enforcement to reject mixed-script LLM hallucinations (e.g., Hangul/Hebrew/CJK/Latin/Sinhala tokens inside HI/TE candidates).
- **Non-Oracle CPU Baselines:**
  - `ComicTextDetector` across 5 books (`45` cached pages: `25` in fold 0, `5` each in folds `1..4`): `IoU>=0.5 F1 = 0.5346`, `IoU>=0.3 F1 = 0.8188`, `IoU>=0.1 F1 = 0.9752` (~98s/page on CPU); per-fold `mean_centre_hit_recall` = `0.9767, 0.9136, 0.9750, 1.0000, 1.0000`.
  - `MangaOcr` across all 5 folds (`1,586` non-empty regions): `CER = 0.0285`, exact normalized match = `1,371/1,586` (`86.44%`). Non-oracle `S2` (`--no-oracle-ja`, with `Exp 1–5` fixes) achieves `100.00%` HI fit (`27.860` corpus chrF++, `24.0 px`) and `99.56%` TE fit (`28.379` corpus chrF++, `18.0 px`).
- **Bubble Margin & Erasure Refinements (`Exp 4–5`):**
  - Always applying `9x9` morphological closing even when `text_mask` is provided prevents anti-aliased stroke halos from fragmenting bubbles; scaling `margin_px <= min(6.0, 0.06 * min(bw, bh, box_w, box_h))` stops over-erosion in narrow vertical bubbles (raising 5-fold bubble `proxy_ok` to `90.17%`).
  - Narrowing flat-median fill threshold in `erase_region` from `std < 25.0` to `std < 8.0` routes gradient skies to Telea inpainting, eliminating flat blotches.
  - Unlocking `n_best = 5` in `runner.py` & `pipeline.py` with adaptive `max_words_hint = 4` for compact bubbles (`fw < 75` or `fw * fh < 6000`) reaches `100.00%` (`225/225`) oracle fit in both HI and TE.

---

## 2026-12-23 — Full 214-Page GPU Detection & Artwork-Preserving Erasure

- **Full 214-Page GPU Detection (`outputs/metrics/detect_5fold_summary.json`, `data/work/detect/`):**
  - Ran `ComicTextDetector` (`input_size=1024`) across all `214` OpenMantra pages on Colab T4 GPU (`scripts/run_full_detect_gpu.py`) and integrated cached detection JSONs and text masks locally for instant Demo UI Live Studio runs (`214/214` cached).
  - Recomputed corpus-wide IoU locally across all `214` pages (`1,592` regions): `IoU >= 0.1` F1 = `0.9778` (`TP=1563, FP=42, FN=29`), `IoU >= 0.3` F1 = `0.7776`, `IoU >= 0.5` F1 = `0.4504`; 5-fold macro `mean_centre_hit_recall = 0.9859` (`0.9814, 0.9751, 0.9862, 0.9897, 0.9969`) and `mean_matched_iou = 0.6302`.
- **Artwork-Preserving Erasure & Merged-Bubble Separation (`exp_07_artwork_preserving_erase`):**
  - Classified textured, screentone, and leaked open regions (`filled_area` post-fill check + outer dark-wall check + panel-border clamping) cleanly as `free_text` in `src/mantraindic/bubble.py`, and added Voronoi sibling separation (`exclude_boxes`) in `src/mantraindic/pipeline.py` to prevent overlapping multi-bubble text collisions.
  - Stopped running global `stroke_mask` subtraction over `text_mask` on non-flat backgrounds in `src/mantraindic/erase.py`, lowered artwork mask dilation from `7×7` (`3 px`) to `3×3` (`1 px`) with targeted pure-white (`> 224`) artist-halo stepping over darker screentone, restricted `_collect_reading_axis_overflow` strictly outside `(x0, y0, x1, y1)`, and added halftone-preserving inpainting (`_inpaint_preserving_screentone`).
  - Improved 5-fold `bubble_proxy_ok` across all `1,592` gold regions to `0.9582` (`95.82%`), and lifted 25-page non-oracle E2E Telugu fit from `193/196` (`98.47%`) to `194/196` (`98.98%`).

