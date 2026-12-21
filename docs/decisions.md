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
  - `ComicTextDetector` on Fold 0 (`balloon_dream`, 25 pages): `mean_centre_hit_recall = 0.9767`, `IoU>=0.5 F1 = 0.5911`, `IoU>=0.3 F1 = 0.849`, `IoU>=0.1 F1 = 0.973` (~98s/page on CPU).
  - `MangaOcr` on 225 gold regions: `CER = 0.0302`, `195/225` (`86.7%`) normalized exact match. Non-oracle `S2` (`--no-oracle-ja`) preserves `99.11%` HI fit (`28.074` corpus chrF++) and `94.22%` TE fit (`28.492` corpus chrF++).
