"""Stage 1: Text region detection using comic-text-detector + Hungarian IoU evaluation."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class DetectedRegion:
    """Single detected text region."""

    box_xyxy: tuple[int, int, int, int]
    score: float
    mask: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "box_xyxy": list(self.box_xyxy),
            "score": float(self.score),
        }


def compute_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union of two (x0, y0, x1, y1) boxes."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_boxes(
    preds: list[tuple[int, int, int, int]],
    gts: list[tuple[int, int, int, int]],
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Match predicted boxes to ground-truth boxes using Hungarian assignment.

    Returns (matched_pairs_with_iou, unmatched_pred_indices, unmatched_gt_indices).
    """
    if not preds or not gts:
        return [], list(range(len(preds))), list(range(len(gts)))

    ious = np.array([[compute_iou(p, g) for g in gts] for p in preds], dtype=np.float64)
    row_ind, col_ind = linear_sum_assignment(-ious)
    pairs: list[tuple[int, int, float]] = []
    matched_p: set[int] = set()
    matched_g: set[int] = set()
    for r, c in zip(row_ind, col_ind):
        val = float(ious[r, c])
        if val >= iou_threshold:
            pairs.append((int(r), int(c), val))
            matched_p.add(int(r))
            matched_g.add(int(c))

    unmatched_p = [i for i in range(len(preds)) if i not in matched_p]
    unmatched_g = [j for j in range(len(gts)) if j not in matched_g]
    return pairs, unmatched_p, unmatched_g


def centre_hit_recall(
    preds: list[tuple[int, int, int, int]],
    gts: list[tuple[int, int, int, int]],
) -> float:
    """Fraction of GT boxes whose centre falls inside at least one predicted box."""
    if not gts:
        return 1.0
    hits = 0
    for gx0, gy0, gx1, gy1 in gts:
        cx = 0.5 * (gx0 + gx1)
        cy = 0.5 * (gy0 + gy1)
        if any(px0 <= cx <= px1 and py0 <= cy <= py1 for px0, py0, px1, py1 in preds):
            hits += 1
    return hits / len(gts)


class ComicTextDetectorWrapper:
    """Lazy wrapper around third_party/comic-text-detector."""

    def __init__(
        self,
        repo_dir: str | Path,
        weights_path: str | Path,
        input_size: int = 1024,
        conf_thresh: float = 0.3,
        device: str | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.weights_path = Path(weights_path).resolve()
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.device = device
        self._detector = None

    def _ensure_loaded(self) -> None:
        if self._detector is not None:
            return
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Detector weights not found: {self.weights_path}")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        # Compatibility aliases for comic-text-detector on NumPy 2.x (keeps third_party unmodified)
        for attr, target in (("bool8", np.bool_), ("float_", np.float64), ("int_", np.int64)):
            if not hasattr(np, attr):
                setattr(np, attr, target)
        import torch
        from inference import TextDetector  # type: ignore

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._detector = TextDetector(
            model_path=str(self.weights_path),
            input_size=self.input_size,
            device=dev,
            conf_thresh=self.conf_thresh,
        )

    def detect(self, image_rgb: np.ndarray) -> tuple[list[DetectedRegion], np.ndarray]:
        """Run detection on an RGB numpy array.

        Returns (regions, full_page_text_mask_uint8).
        """
        self._ensure_loaded()
        assert self._detector is not None
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        from utils.textmask import REFINEMASK_INPAINT  # type: ignore

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        _mask, mask_refined, blk_list = self._detector(
            image_bgr, refine_mode=REFINEMASK_INPAINT, keep_undetected_mask=True
        )
        h, w = image_rgb.shape[:2]
        regions: list[DetectedRegion] = []
        for blk in blk_list:
            x0, y0, x1, y1 = [int(v) for v in blk.xyxy]
            x0 = max(0, min(x0, w - 1))
            y0 = max(0, min(y0, h - 1))
            x1 = max(x0 + 1, min(x1, w))
            y1 = max(y0 + 1, min(y1, h))
            crop_mask = mask_refined[y0:y1, x0:x1] if mask_refined is not None else None
            score = float(getattr(blk, "prob", 1.0) or 1.0)
            regions.append(
                DetectedRegion(box_xyxy=(x0, y0, x1, y1), score=score, mask=crop_mask)
            )
        return regions, mask_refined


def load_or_run_detect(
    detector: ComicTextDetectorWrapper,
    page_id: str,
    image_rgb: np.ndarray,
    cache_dir: str | Path,
) -> tuple[list[DetectedRegion], np.ndarray | None]:
    """Load cached detections if present, else run detector and cache JSON + mask."""
    cdir = Path(cache_dir) / "detect"
    cdir.mkdir(parents=True, exist_ok=True)
    safe_id = page_id.replace(":", "_")
    json_path = cdir / f"{safe_id}.json"
    mask_path = cdir / f"{safe_id}_mask.png"

    if json_path.exists() and mask_path.exists():
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        full_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        regions: list[DetectedRegion] = []
        for item in data.get("regions", []):
            x0, y0, x1, y1 = item["box_xyxy"]
            crop_mask = full_mask[y0:y1, x0:x1] if full_mask is not None else None
            regions.append(
                DetectedRegion(
                    box_xyxy=(x0, y0, x1, y1),
                    score=float(item.get("score", 1.0)),
                    mask=crop_mask,
                )
            )
        return regions, full_mask

    regions, full_mask = detector.detect(image_rgb)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"page_id": page_id, "regions": [r.to_dict() for r in regions]},
            f,
            indent=2,
        )
    if full_mask is not None:
        cv2.imwrite(str(mask_path), full_mask)
    return regions, full_mask
