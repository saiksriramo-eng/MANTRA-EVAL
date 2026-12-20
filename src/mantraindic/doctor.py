"""Startup self-check (`doctor` command per BUILD_SPEC.md §7.3)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from PIL import ImageFont, features

from mantraindic.config import load_config
from mantraindic.data import find_annotation_file, load_dataset


def run_doctor(config_path: str | Path = "configs/default.yaml", load_models: bool = True) -> bool:
    """Run all startup checks and print PASS/FAIL. Returns True if all required checks pass."""
    cfg: dict[str, Any] = load_config(config_path)
    all_ok = True

    def report(name: str, ok: bool, detail: str, required: bool = True) -> None:
        nonlocal all_ok
        status = "PASS" if ok else ("FAIL" if required else "WARN")
        print(f"[{status}] {name}: {detail}")
        if required and not ok:
            all_ok = False

    # 1. Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    report("Python version", sys.version_info >= (3, 9), py_ver)

    # 2. PyTorch + device
    try:
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        report("PyTorch", True, f"{torch.__version__} (device={dev})")
    except Exception as exc:
        report("PyTorch", False, str(exc))

    # 3. PIL raqm
    has_raqm = bool(features.check("raqm"))
    report(
        "Pillow raqm",
        has_raqm,
        "libraqm available" if has_raqm else "libraqm missing (browser backend will be used)",
        required=False,
    )

    # 4. Fonts present and readable
    fonts_dir = Path(cfg["paths"]["fonts"])
    font_map = cfg["typeset"]["fonts"]
    fonts_ok = True
    font_details = []
    for lang, fname in font_map.items():
        fpath = fonts_dir / fname
        if not fpath.exists():
            fonts_ok = False
            font_details.append(f"{lang}:MISSING({fpath})")
        else:
            try:
                ImageFont.truetype(str(fpath), size=16)
                font_details.append(f"{lang}:OK")
            except Exception as exc:
                fonts_ok = False
                font_details.append(f"{lang}:ERR({exc})")
    report("Fonts", fonts_ok, ", ".join(font_details))

    # 5. Playwright Chromium launch
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chromium", headless=True)
            browser.close()
        report("Playwright Chromium", True, "launched headless Chromium")
    except Exception as exc:
        report("Playwright Chromium", False, str(exc))

    # 6. Dataset found
    try:
        ds_dir = Path(cfg["paths"]["dataset"])
        ann_file = find_annotation_file(ds_dir)
        pages = load_dataset(ds_dir)
        n_regions = sum(len(p.regions) for p in pages)
        report(
            "OpenMantra dataset",
            len(pages) > 0,
            f"found {ann_file.name}, {len(pages)} pages, {n_regions} regions",
        )
    except Exception as exc:
        report("OpenMantra dataset", False, str(exc))

    # 7. API key
    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    report(
        "GEMINI_API_KEY",
        True,
        "present" if has_key else "not set (LLM stage disabled)",
        required=False,
    )

    if load_models:
        # 8. Detector weights load
        try:
            from mantraindic.detect import ComicTextDetectorWrapper

            det_cfg = cfg["detect"]
            det = ComicTextDetectorWrapper(
                repo_dir=det_cfg["repo_dir"],
                weights_path=det_cfg["weights_path"],
                input_size=int(det_cfg.get("input_size", 1024)),
                conf_thresh=float(det_cfg.get("score_threshold", 0.3)),
            )
            det._ensure_loaded()
            report("Detector weights", True, f"loaded {det_cfg['weights_path']}")
        except Exception as exc:
            report("Detector weights", False, str(exc))

        # 9. manga-ocr loads
        try:
            from mantraindic.ocr import MangaOcrWrapper

            mocr = MangaOcrWrapper()
            mocr._ensure_loaded()
            report("manga-ocr", True, "model loaded")
        except Exception as exc:
            report("manga-ocr", False, str(exc))

        # 10. IndicTrans2 200M loads and translates one sentence to hi & te
        try:
            from mantraindic.translate.indictrans import IndicTransTranslator

            tr = IndicTransTranslator(
                model_name=cfg["translate"].get(
                    "indictrans_model", "ai4bharat/indictrans2-en-indic-dist-200M"
                )
            )
            hi = tr.translate_nbest(["Hurry up!"], tgt_lang="hi", n_best=1)[0][0]
            te = tr.translate_nbest(["Hurry up!"], tgt_lang="te", n_best=1)[0][0]
            report("IndicTrans2", True, f"hi='{hi}', te='{te}'")
        except Exception as exc:
            report("IndicTrans2", False, str(exc))

    return all_ok
