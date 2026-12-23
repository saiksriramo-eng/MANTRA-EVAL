# MantraIndic — Google Colab GPU Full Detection Guide (214 Pages)

> **Instructions for Gemini in Google Colab:**  
> You are assisting the user in running full 5-fold text detection (`214` manga pages) for the **MantraIndic (`MANTRA-EVAL`)** project on a Colab NVIDIA GPU.  
> Follow these rules strictly:
> 1. Verify a CUDA GPU is active (`nvidia-smi` / `torch.cuda.is_available() == True`) before running detection. If on CPU, stop and tell the user to switch to **Runtime → Change runtime type → T4 GPU**.
> 2. **Do NOT run `pip install -r requirements.txt`** (it can downgrade/overwrite Colab's CUDA-enabled PyTorch). Install only the lightweight missing packages listed in Step 2 with `--no-deps` for `mantraindic`.
> 3. Keep `setuptools<81` pinned (required because `comic-text-detector` imports `pkg_resources`).
> 4. Generate and execute Steps 1–5 in order in the Colab notebook, print the final 5-fold summary JSON, and trigger the zip download at the end.

---

## Overview

- **Repository:** `https://github.com/saiksriramo-eng/MANTRA-EVAL.git`
- **Detector:** `dmMaze/comic-text-detector` (`comictextdetector.pt`, `input_size=1024`, `score_threshold=0.3`)
- **Dataset:** `mantra-inc/open-mantra-dataset` (`5` books, `214` pages, `1,592` regions, `~36.9 MB`)
- **Goal:** Generate `outputs/metrics/detect_{0..4}.json`, `outputs/metrics/detect_5fold_summary.json`, and the cached detection masks/JSONs (`data/work/detect/`) across all 214 pages in ~3–6 minutes on GPU.

---

## Step 1 — Verify Colab GPU Runtime

Run this cell first to confirm CUDA is active:

```python
import torch

!nvidia-smi
assert torch.cuda.is_available(), "No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU."
print("CUDA ready:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__)
```

---

## Step 2 — Clone Repos, Download Detector Weights & Dataset, Install Lightweight Deps

Run this single setup cell (`~1.5–2 min`):

```bash
%%bash
set -e
cd /content

# 1. Clone MantraIndic project
rm -rf MANTRA-EVAL
git clone --depth 1 https://github.com/saiksriramo-eng/MANTRA-EVAL.git
cd MANTRA-EVAL

# 2. Clone comic-text-detector (GPL-3.0, kept unmodified) & download weights (76.2 MB)
mkdir -p third_party
git clone --depth 1 https://github.com/dmMaze/comic-text-detector.git third_party/comic-text-detector
mkdir -p third_party/comic-text-detector/data
curl -L --fail -o third_party/comic-text-detector/data/comictextdetector.pt \
  https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt

# 3. Clone OpenMantra dataset (36.9 MB)
mkdir -p data/raw
git clone --depth 1 https://github.com/mantra-inc/open-mantra-dataset.git data/raw/open-mantra-dataset

# 4. Install only missing lightweight packages (preserve Colab's CUDA PyTorch)
pip install -q "setuptools<81" typer python-dotenv jiwer pyclipper shapely torchsummary wandb sacrebleu
pip install -q --no-deps -e .
```

Quick sanity check (`%cd /content/MANTRA-EVAL` so all relative paths resolve cleanly):

```python
%cd /content/MANTRA-EVAL
from mantraindic.config import load_config
from mantraindic.data import load_dataset
from mantraindic.detect import ComicTextDetectorWrapper

cfg = load_config("configs/default.yaml")
pages = load_dataset(cfg["paths"]["dataset"])
det = ComicTextDetectorWrapper(
    cfg["detect"]["repo_dir"],
    cfg["detect"]["weights_path"],
    input_size=int(cfg["detect"].get("input_size", 1024)),
    conf_thresh=float(cfg["detect"].get("score_threshold", 0.3)),
)
det._ensure_loaded()
print(f"Ready: {len(pages)} pages loaded, detector device={det._detector.device}")
```

---

## Step 3 — Run Full 214-Page Detection Across All 5 Folds on GPU

`scripts/run_full_detect_gpu.py` runs `mantraindic eval --stage detect --fold {0..4}`.  
`ComicTextDetectorWrapper` in `src/mantraindic/detect.py` automatically uses `cuda` when `torch.cuda.is_available()` is `True`.

```python
%cd /content/MANTRA-EVAL
!python scripts/run_full_detect_gpu.py --config configs/default.yaml
```

*(Expected runtime on Colab T4 GPU: ~1–3 minutes for all 214 pages across folds 0–4.)*

---

## Step 4 — Aggregate Full 214-Page Summary (`IoU >= 0.5 / 0.3 / 0.1` + 5-Fold Means)

Run this cell to inspect per-fold metrics and compute the exact corpus-wide 214-page `IoU >= 0.5`, `IoU >= 0.3`, and `IoU >= 0.1` scores:

```python
%cd /content/MANTRA-EVAL
import json
from pathlib import Path
from mantraindic.config import load_config
from mantraindic.data import load_dataset
from mantraindic.detect import match_boxes

cfg = load_config("configs/default.yaml")
pages = {p.page_id: p for p in load_dataset(cfg["paths"]["dataset"])}

fold_metrics = []
for f_idx in range(5):
    fp = Path(f"outputs/metrics/detect_{f_idx}.json")
    fold_metrics.append(json.loads(fp.read_text(encoding="utf-8")))

det_files = sorted(Path("data/work/detect").glob("*.json"))
iou_summary = {}
for thr in (0.5, 0.3, 0.1):
    tp = fp = fn = 0
    for df in det_files:
        book, idx = df.stem.rsplit("_", 1)
        pid = f"{book}:{idx}"
        if pid not in pages:
            continue
        d = json.loads(df.read_text(encoding="utf-8"))
        preds = [tuple(r["box_xyxy"]) for r in d.get("regions", [])]
        gts = [r.box_xyxy for r in pages[pid].regions]
        pairs, un_p, un_g = match_boxes(preds, gts, iou_threshold=thr)
        tp += len(pairs)
        fp += len(un_p)
        fn += len(un_g)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    iou_summary[f"IoU>={thr}"] = {
        "pages": len(det_files),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }

summary = {
    "total_cached_pages": len(det_files),
    "folds": fold_metrics,
    "macro_5fold_centre_hit_recall": round(
        sum(f["mean_centre_hit_recall"] for f in fold_metrics) / len(fold_metrics), 4
    ),
    "macro_5fold_matched_iou": round(
        sum(f["mean_matched_iou"] for f in fold_metrics) / len(fold_metrics), 4
    ),
    "corpus_iou": iou_summary,
}
out_path = Path("outputs/metrics/detect_5fold_summary.json")
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
```

---

## Step 5 — Package & Download Outputs Back to Local Workspace

Run this cell to zip all metrics and the 214-page detection cache and trigger a browser download:

```python
%cd /content/MANTRA-EVAL
from google.colab import files

!zip -rq /content/mantra_gpu_detect_outputs.zip \
  outputs/metrics/detect_*.json \
  data/work/detect/
files.download("/content/mantra_gpu_detect_outputs.zip")
```

### After Downloading Locally

1. Unzip `mantra_gpu_detect_outputs.zip` directly into `d:\mantra-internship-demo-eval\` (so `outputs/metrics/detect_{0..4}.json`, `outputs/metrics/detect_5fold_summary.json`, and `data/work/detect/` overwrite/merge cleanly).
2. Share `detect_5fold_summary.json` (or ask your local assistant) to update `docs/phase4_report.md`, `docs/experiments.md`, and `README.md` with the 100% 214-page corpus detection numbers.
