"""Stage 5: Erase original Japanese text from bubbles and free-text regions."""

from __future__ import annotations

import cv2
import numpy as np

from mantraindic.bubble import BubbleInterior


def erase_region(
    image_rgb: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    interior: BubbleInterior,
    text_mask: np.ndarray | None = None,
    dilate_px: int = 3,
    bright_threshold: int = 200,
) -> np.ndarray:
    """Erase text strokes in-place on a copy of image_rgb for one region.

    For `bubble` regions: fills the dilated text mask with the median colour of
    non-text interior pixels when the interior is flat, else falls back to Telea inpaint.
    For `free_text` regions: uses Telea inpaint on the dilated mask.
    """
    out = image_rgb.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = box_xyxy
    x0 = max(0, min(x0, w - 1))
    y0 = max(0, min(y0, h - 1))
    x1 = max(x0 + 1, min(x1, w))
    y1 = max(y0 + 1, min(y1, h))

    # Build a full-page binary mask of the text to erase within this box
    local_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    roi_gray = cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    if text_mask is not None and text_mask.shape == (y1 - y0, x1 - x0):
        local_mask = (text_mask > 127).astype(np.uint8) * 255
        if interior.kind != "bubble":
            local_bg = cv2.medianBlur(roi_gray, 15)
            stroke_mask = ((local_bg.astype(np.int16) - roi_gray.astype(np.int16)) > 45).astype(np.uint8) * 255
            local_mask = cv2.bitwise_or(local_mask, stroke_mask)
    else:
        if interior.kind == "bubble":
            local_mask = (roi_gray < bright_threshold).astype(np.uint8) * 255
        else:
            # For free_text on gradients/artwork, target sharp dark strokes relative to local background
            local_bg = cv2.medianBlur(roi_gray, 15)
            local_mask = ((local_bg.astype(np.int16) - roi_gray.astype(np.int16)) > 45).astype(np.uint8) * 255

    if dilate_px > 0:
        kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
        local_mask = cv2.dilate(local_mask, kernel, iterations=1)

    if interior.kind == "bubble":
        # Compute interior mask inside the box to find non-text background color
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [interior.interior_polygon], 255)
        box_poly = poly_mask[y0:y1, x0:x1]
        bg_pixels = out[y0:y1, x0:x1][(box_poly > 0) & (local_mask == 0)]
        if len(bg_pixels) >= 10:
            std = float(np.std(bg_pixels))
            if std < 8.0:
                fill_color = np.median(bg_pixels, axis=0).astype(np.uint8)
                out[y0:y1, x0:x1][local_mask > 0] = fill_color
                return out

    # Fallback / free_text: Telea inpainting on ROI with small context border
    pad = 8
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    roi = out[ry0:ry1, rx0:rx1]
    inpaint_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    inpaint_mask[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0] = local_mask
    inpainted = cv2.inpaint(roi, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    out[ry0:ry1, rx0:rx1] = inpainted
    return out
