# MantraIndic (`MANTRA-EVAL`)

End-to-end Japanese-to-Indic (**Hindi** & **Telugu**) manga translation, bubble-aware layout fitting, and 5-fold cross-book evaluation pipeline on the OpenMantra dataset.

## Architecture

1. **Text Detection (`src/mantraindic/detect.py`):** `ComicTextDetectorWrapper` (`third_party/comic-text-detector`, `input_size=1024`, `score_threshold=0.3`) with Hungarian IoU & centre-hit evaluation.
2. **Bubble Interior Estimation (`src/mantraindic/bubble.py`):** Connected-component bubble segmentation, `9x9` morphological text-stroke bridging, distance-transform safety margin capped to box scale (`<= 6.0` px), textured/leaked `free_text` detection with panel-border clamping, and Voronoi sibling separation (`exclude_boxes`) for merged bubbles (`95.82%` 5-fold `proxy_ok` across `1,592` regions).
3. **Japanese OCR (`src/mantraindic/ocr.py`):** `MangaOcrWrapper` (`kha-white/manga-ocr-base`) with `4%` box padding and minimum-ink gating (`CER` & normalized exact match).
4. **Translation & Candidate Selection (`src/mantraindic/translate/`):**
   - **`S1`:** `JA -> EN` (Gemini LLM) `-> Indic` (`ai4bharat/indictrans2-en-indic-dist-200M`)
   - **`S2` (Primary):** Direct `JA -> Indic` (Gemini LLM, `gemini-3.5-flash-lite`) with `3` prev / `1` next context lines, per-book character glossaries (`configs/characters.yaml`), script-purity filtering (`is_target_script_pure`), and adaptive length budgets for narrow bubbles
   - **`S3` (Oracle Diagnostic):** Ground-truth `EN -> IndicTrans2`
   - Fit-aware `n_best=5` selection (`select_candidate`) picking the first script-pure candidate that fits inside `fit_rect` at `>= 11` px.
5. **Erasure (`src/mantraindic/erase.py`):** Flat median fill for uniform bubbles (`std < 8.0`) and artwork-preserving `1 px` masked + halftone-preserving Telea inpainting for shaded/screentone skies and `free_text`.
6. **Typesetting (`src/mantraindic/typeset/`):** `PlaywrightBrowserRenderer` (HarfBuzz/Chromium Indic shaping for Devanagari & Telugu using `NotoSansDevanagari-Regular.ttf` / `NotoSansTelugu-Regular.ttf`) with binary-search font sizing (`11`–`40` px, `line_height=1.45`).

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
playwright install chromium
```

Set `GEMINI_API_KEY` in `.env` (see `.env.example`). Keep `data/raw/open-mantra-dataset` and `third_party/comic-text-detector` local per `.gitignore` (CC BY-NC 4.0 / GPL-3.0).

Verify environment:
```powershell
python -m mantraindic.cli doctor
pytest -q
```

---

## CLI Usage

Launch the interactive presentation Demo Web UI (`http://127.0.0.1:8765`):
```powershell
python -m mantraindic.cli demo
```

Run end-to-end on one page (non-oracle by default):
```powershell
python -m mantraindic.cli run --page balloon_dream:002 --lang hi --system S2 --out outputs/demo
```

Evaluate individual stages across the 5 book-level folds (`data/splits/folds.json`):
```powershell
python -m mantraindic.cli eval --stage bubble --fold -1
python -m mantraindic.cli eval --stage ocr --fold -1
python -m mantraindic.cli eval --stage detect --fold -1 --limit-pages 5
python -m mantraindic.cli eval --stage translate --systems S1,S2,S3 --lang te --fold -1
python -m mantraindic.cli eval --stage translate --systems S2 --lang te --fold -1 --no-oracle-ja
```

---

## Key Evaluation Results (5-Book Cross-Validation)

### Translation & Typesetting (`S2` Primary System, 225 Gold Regions)

| Variant | Lang | Corpus chrF++ | 5-Book Macro chrF++ | Fit Rate | Median Font |
| --- | --- | ---: | ---: | ---: | ---: |
| Phase 2 Baseline (`S2` Oracle JA) | `hi` | 27.810 | 27.559 | 96.00% | 19.0 px |
| **Phase 3 Final (`S2` Oracle JA)** | `hi` | **28.647** | **28.371** | **100.00%** | **23.0 px** |
| **Phase 3 Final (`S2` Non-Oracle OCR)** | `hi` | **27.860** | **27.567** | **100.00%** | **24.0 px** |
| Phase 2 Baseline (`S2` Oracle JA) | `te` | 27.666 | 27.580 | 88.89% | 15.0 px |
| **Phase 3 Final (`S2` Oracle JA)** | `te` | **29.588** | **29.377** | **100.00%** | **19.0 px** |
| **Phase 3 Final (`S2` Non-Oracle OCR)** | `te` | **28.379** | **28.065** | **99.56%** | **18.0 px** |

### Upstream & End-to-End Non-Oracle Results

- **25-Page Balanced Non-Oracle E2E (`oracle_boxes=False`, `oracle_ja=False`, `196` regions across `5` books):**
  - **Hindi (`hi`):** **`99.49%`** fit (`195/196`, `100%` of translated dialogue), **`100.00%`** script-pure (`196/196`), `21.0 px` median font.
  - **Telugu (`te`):** **`98.47%`** fit (`193/196`), **`100.00%`** script-pure (`196/196`), `17.0 px` median font.
- **Detection (Full `214`-page corpus across 5 books, Colab T4 GPU, `input_size=1024`):** `IoU >= 0.1` F1 = **`0.9778`** (`TP=1563, FP=42, FN=29`), `IoU >= 0.3` F1 = `0.7776`, `IoU >= 0.5` F1 = `0.4504`, 5-fold macro `centre_hit_recall = 0.9859` (all `214` pages cached in `data/work/detect/`). Live CPU mode (`live_cpu_input_size: 640`) for custom uploads achieves **`4.43×` speedup** (`78.99 s` vs `349.68 s` warm).
- **Bubble Interior (`1,592` regions across 5 books):** 5-fold `proxy_ok` mean improved from **`63.50%`** → **`95.82%`** (with artwork-preserving `free_text` detection and merged-bubble separation).
- **OCR (`1,586` regions across 5 books):** `CER = 0.0285`, normalized exact match = **`86.44%`** (`1,371 / 1,586`).

See [docs/phase4_report.md](docs/phase4_report.md), [docs/experiments.md](docs/experiments.md), and [docs/decisions.md](docs/decisions.md) for full details.
