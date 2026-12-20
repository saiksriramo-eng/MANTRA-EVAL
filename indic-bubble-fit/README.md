# indic-bubble-fit

In a `90 × 80 px` narrow speech-bubble proxy at `14 px`, an English-calibrated length limit (`<= 44`) misclassifies `8/20` Hindi lines as false fails under code-point counting (`0 FP / 8 FN`) and `8/20` Telugu lines as false passes under grapheme-cluster counting (`8 FP / 0 FN`). Even when calibrated per script, Telugu requires a much tighter grapheme limit (`<= 24`, `2/20` errors) than Hindi (`<= 42`, `0/20` errors) or English (`<= 44`, `1/20` errors) because Telugu syllables are wider.

## Method

- **Test set:** 20 original manga-style dialogue lines (`lines.json`) translated into Hindi (Devanagari) and Telugu (Telugu script).
- **Fonts:** Google Fonts `Noto Sans` (English), `Noto Sans Devanagari` (Hindi), and `Noto Sans Telugu` (Telugu), verified loaded via `document.fonts.check(...)` before measuring.
- **Box sizes:** `narrow_90x80` (`90 × 80 px`, tight manga speech-bubble proxy) and `wide_140x90` (`140 × 90 px`, wider baseline where `19/20` English and `20/20` Hindi/Telugu lines fit at `14 px`).
- **Pass threshold & sensitivity:** `>= 14 px` max fitting font size as the primary threshold, with sensitivity checks at `12 px` and `16 px`.
- **DOM vs. Canvas measurement:** Binary search (`6 px` to `40 px`, `0.25 px` precision) on both a real hidden Chrome DOM `<div>` (`line-height: normal`, `dom_max_px`) and an HTML5 Canvas formula with fixed `1.35` line height (`canvas_max_px`).

## Results (`narrow_90x80`, Chrome DOM `dom_max_px`)

| Threshold | Best EN Limit | Lang | Actual Pass | EN Limit (Code Pts) Err (FP/FN) | EN Limit (Graphemes) Err (FP/FN) | Per-Script Code Pts (Err) | Per-Script Graphemes (Err) |
|-----------|---------------|------|-------------|---------------------------------|----------------------------------|---------------------------|----------------------------|
| `>= 12 px` | `<= 56` (EN `20/20`) | `en` | `15/20` | `0/20 (0 FP / 0 FN)` | `0/20 (0 FP / 0 FN)` | `<= 56 (0/20)` | `<= 56 (0/20)` |
| `>= 12 px` | `<= 56` | `hi` | `20/20` | `7/20 (0 FP / 7 FN)` | `0/20 (0 FP / 0 FN)` | `<= 66 (0/20)` | `<= 48 (0/20)` |
| `>= 12 px` | `<= 56` | `te` | `18/20` | `1/20 (0 FP / 1 FN)` | `2/20 (2 FP / 0 FN)` | `<= 66 (1/20)` | `<= 38 (1/20)` |
| `>= 14 px` | `<= 44` (EN `19/20`) | `en` | `12/20` | `1/20 (0 FP / 1 FN)` | `1/20 (0 FP / 1 FN)` | `<= 44 (1/20)` | `<= 44 (1/20)` |
| `>= 14 px` | `<= 44` | `hi` | `17/20` | `8/20 (0 FP / 8 FN)` | `0/20 (0 FP / 0 FN)` | `<= 63 (0/20)` | `<= 42 (0/20)` |
| `>= 14 px` | `<= 44` | `te` | `12/20` | `2/20 (1 FP / 1 FN)` | `8/20 (8 FP / 0 FN)` | `<= 44 (2/20)` | `<= 24 (2/20)` |
| `>= 16 px` | `<= 30` (EN `20/20`) | `en` | `5/20` | `0/20 (0 FP / 0 FN)` | `0/20 (0 FP / 0 FN)` | `<= 30 (0/20)` | `<= 30 (0/20)` |
| `>= 16 px` | `<= 30` | `hi` | `8/20` | `3/20 (0 FP / 3 FN)` | `2/20 (2 FP / 0 FN)` | `<= 38 (0/20)` | `<= 26 (1/20)` |
| `>= 16 px` | `<= 30` | `te` | `5/20` | `1/20 (0 FP / 1 FN)` | `11/20 (11 FP / 0 FN)` | `<= 28 (1/20)` | `<= 16 (1/20)` |

![Narrow Speech Bubble Proxy Scatter Chart](scatter_narrow_90x80.png)

![Visual Bubble Comparison (L15 at 14px in 90x80 box)](bubble_comparison.png)
<!-- Replace or capture bubble_comparison.png by opening http://localhost:8000/preview.html in Chrome -->

## How to Reproduce

1. Start a local static server inside `indic-bubble-fit`:
   ```bash
   python -m http.server 8000
   ```
2. Open `http://localhost:8000/measure.html` in Google Chrome, confirm all three Noto fonts report `LOADED`, and save the downloaded `results.csv` into `indic-bubble-fit/`.
3. Run the analysis script to print all tables and regenerate `scatter_narrow_90x80.png`:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python analyze.py
   ```
4. *(Optional)* Open `http://localhost:8000/preview.html` in Chrome to inspect `L15` side by side at `14 px` inside `90 × 80 px` boxes and save a screenshot as `bubble_comparison.png`.

## Limitations

- Small sample of 20 original English lines and their Hindi/Telugu translations, not a full manga corpus.
- Tested with a single font family (`Noto Sans` / `Noto Sans Devanagari` / `Noto Sans Telugu`) in Chrome on Windows.
- Uses rectangular proxy boxes (`90 × 80 px` and `140 × 90 px`) rather than oval or irregular manga speech-bubble shapes.
- Measures horizontal text only; vertical typesetting is not tested.
- This is an independent, minimal measurement study—not real manga pages and not Mantra's production typesetting system.

## References

- W3C Indic Layout Requirements (`ilreq`)
- W3C Devanagari Gap Analysis (`deva-gap`)
- Hinata et al., *OpenMantra: A Dataset for Manga Translation* (AAAI 2021)
