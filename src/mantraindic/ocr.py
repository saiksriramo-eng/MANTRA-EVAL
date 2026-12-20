"""Stage 3: Japanese OCR using manga-ocr with ink-ratio gate and NFKC CER."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import jiwer
import numpy as np
from PIL import Image


@dataclass
class OcrResult:
    """Output of Stage 3 OCR for a single region."""

    text_ja: str
    ink_ratio: float
    skipped: bool


def normalize_ja(text: str) -> str:
    """NFKC-normalise and strip all whitespace for Japanese CER comparison."""
    norm = unicodedata.normalize("NFKC", text or "")
    return "".join(norm.split())


def compute_cer(predictions: list[str], references: list[str]) -> float:
    """Compute character error rate after NFKC normalisation and whitespace removal."""
    norm_preds = [normalize_ja(p) for p in predictions]
    norm_refs = [normalize_ja(r) for r in references]
    valid = [(p, r) for p, r in zip(norm_preds, norm_refs) if r]
    if not valid:
        return 0.0
    return float(jiwer.cer([r for _, r in valid], [p for p, _ in valid]))


def compute_ink_ratio(crop_rgb: np.ndarray, dark_threshold: int = 128) -> float:
    """Fraction of dark pixels in the crop."""
    if crop_rgb.size == 0:
        return 0.0
    if crop_rgb.ndim == 3:
        gray = np.mean(crop_rgb, axis=2)
    else:
        gray = crop_rgb
    return float(np.mean(gray < dark_threshold))


def crop_with_padding(
    image_rgb: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    pad_ratio: float = 0.04,
) -> np.ndarray:
    """Crop box_xyxy with proportional padding clipped to image bounds."""
    h, w = image_rgb.shape[:2]
    x0, y0, x1, y1 = box_xyxy
    pad_x = int(round((x1 - x0) * pad_ratio))
    pad_y = int(round((y1 - y0) * pad_ratio))
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(w, x1 + pad_x)
    cy1 = min(h, y1 + pad_y)
    return image_rgb[cy0:cy1, cx0:cx1]


class MangaOcrWrapper:
    """Singleton-style wrapper around MangaOcr with empty-crop ink gate."""

    def __init__(self, pad_ratio: float = 0.04, min_ink_ratio: float = 0.01) -> None:
        self.pad_ratio = pad_ratio
        self.min_ink_ratio = min_ink_ratio
        self._mocr = None

    def _ensure_loaded(self) -> None:
        if self._mocr is None:
            from manga_ocr import MangaOcr

            self._mocr = MangaOcr()

    def read_region(
        self, image_rgb: np.ndarray, box_xyxy: tuple[int, int, int, int]
    ) -> OcrResult:
        """Run OCR on a single region crop."""
        crop = crop_with_padding(image_rgb, box_xyxy, self.pad_ratio)
        ink = compute_ink_ratio(crop)
        if crop.size == 0 or ink < self.min_ink_ratio:
            return OcrResult(text_ja="", ink_ratio=ink, skipped=True)

        self._ensure_loaded()
        assert self._mocr is not None
        pil_crop = Image.fromarray(crop)
        text = self._mocr(pil_crop)
        return OcrResult(text_ja=text.strip(), ink_ratio=ink, skipped=False)
