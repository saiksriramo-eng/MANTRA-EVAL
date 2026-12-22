"""Stage 5: Erase original Japanese text from bubbles and free-text regions."""

from __future__ import annotations

import cv2
import numpy as np

from mantraindic.bubble import BubbleInterior


def _collect_reading_axis_overflow(
    gray: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    local_mask: np.ndarray,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Extend erase mask along the reading axis for clipped strokes (e.g., vertical 'ー').

    Only adds dark stroke components that are connected to the interior mask or
    sit detached in the central reading column without touching the padded ROI border.
    Returns (extended_box_xyxy, extended_local_mask).
    """
    h, w = gray.shape
    x0, y0, x1, y1 = box_xyxy
    bw = x1 - x0
    bh = y1 - y0
    pad_v = min(32, int(0.22 * bh)) if bh > 1.8 * bw else 0
    pad_h = min(32, int(0.22 * bw)) if bw > 1.8 * bh else 0
    if pad_v == 0 and pad_h == 0:
        return box_xyxy, local_mask

    ex0, ey0 = max(0, x0 - pad_h), max(0, y0 - pad_v)
    ex1, ey1 = min(w, x1 + pad_h), min(h, y1 + pad_v)
    eh, ew = ey1 - ey0, ex1 - ex0

    ext_mask = np.zeros((eh, ew), dtype=np.uint8)
    ext_mask[y0 - ey0 : y1 - ey0, x0 - ex0 : x1 - ex0] = local_mask

    ext_gray = gray[ey0:ey1, ex0:ex1]
    ext_bg = cv2.medianBlur(ext_gray, 15)
    cand = ((ext_bg.astype(np.int16) - ext_gray.astype(np.int16)) > 45).astype(np.uint8)

    # Seed inside original box so connected strokes extending across box boundary are kept
    seed = np.zeros((eh, ew), dtype=np.uint8)
    seed[y0 - ey0 : y1 - ey0, x0 - ex0 : x1 - ex0] = (local_mask > 0).astype(np.uint8)
    combined = np.where((cand > 0) | (seed > 0), 1, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined)
    ix0, iy0 = x0 - ex0, y0 - ey0
    ix1, iy1 = x1 - ex0, y1 - ey0
    cx_lo = ix0 + int(0.2 * bw)
    cx_hi = ix1 - int(0.2 * bw)
    cy_lo = iy0 + int(0.2 * bh)
    cy_hi = iy1 - int(0.2 * bh)
    max_comp_area = max(60, int(0.25 * bw * bh))

    extra = np.zeros((eh, ew), dtype=np.uint8)
    for lab in range(1, num_labels):
        lx, ly, lw, lh, area = [int(v) for v in stats[lab]]
        # Reject components touching the outer padded boundary (likely panel/bubble frame)
        touches_border = (
            (pad_v > 0 and (ly <= 1 or (ly + lh) >= eh - 1))
            or (pad_h > 0 and (lx <= 1 or (lx + lw) >= ew - 1))
        )
        if touches_border or area > max_comp_area:
            continue
        comp_mask = labels == lab
        connects_to_seed = bool(np.any(seed[comp_mask]))
        in_reading_strip = (
            (pad_v > 0 and lx >= cx_lo and (lx + lw) <= cx_hi)
            or (pad_h > 0 and ly >= cy_lo and (ly + lh) <= cy_hi)
        )
        if connects_to_seed or in_reading_strip:
            extra[comp_mask] = 255

    ext_mask = cv2.bitwise_or(ext_mask, extra)
    return (ex0, ey0, ex1, ey1), ext_mask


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
        local_bg = cv2.medianBlur(roi_gray, 15)
        stroke_mask = ((local_bg.astype(np.int16) - roi_gray.astype(np.int16)) > 45).astype(np.uint8) * 255
        if interior.kind != "bubble":
            local_mask = cv2.bitwise_or(local_mask, stroke_mask)
        else:
            # Inside bubble polygon (safely eroded away from bubble wall), catch strokes missed by text_mask
            poly_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [interior.interior_polygon], 255)
            safe_poly = cv2.erode(poly_mask[y0:y1, x0:x1], np.ones((5, 5), np.uint8))
            local_mask = cv2.bitwise_or(local_mask, cv2.bitwise_and(stroke_mask, safe_poly))
    else:
        if interior.kind == "bubble":
            local_mask = (roi_gray < bright_threshold).astype(np.uint8) * 255
        else:
            # For free_text on gradients/artwork, target sharp dark strokes relative to local background
            local_bg = cv2.medianBlur(roi_gray, 15)
            local_mask = ((local_bg.astype(np.int16) - roi_gray.astype(np.int16)) > 45).astype(np.uint8) * 255

    # Extend along reading axis if a clipped thin stroke (e.g., vertical 'ー') crosses box boundary
    full_gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    (ex0, ey0, ex1, ey1), ext_mask = _collect_reading_axis_overflow(
        full_gray, (x0, y0, x1, y1), local_mask
    )

    if dilate_px > 0:
        kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
        ext_mask = cv2.dilate(ext_mask, kernel, iterations=1)

    if interior.kind == "bubble":
        # Compute interior mask inside the extended box to find non-text background color
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [interior.interior_polygon], 255)
        box_poly = poly_mask[ey0:ey1, ex0:ex1]
        bg_pixels = out[ey0:ey1, ex0:ex1][(box_poly > 0) & (ext_mask == 0)]
        if len(bg_pixels) >= 10:
            std = float(np.std(bg_pixels))
            if std < 8.0:
                fill_color = np.median(bg_pixels, axis=0).astype(np.uint8)
                out[ey0:ey1, ex0:ex1][ext_mask > 0] = fill_color
                return out

    # Fallback / free_text: Telea inpainting on ROI with small context border
    pad = 8
    rx0, ry0 = max(0, ex0 - pad), max(0, ey0 - pad)
    rx1, ry1 = min(w, ex1 + pad), min(h, ey1 + pad)
    roi = out[ry0:ry1, rx0:rx1]
    inpaint_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    inpaint_mask[ey0 - ry0 : ey1 - ry0, ex0 - rx0 : ex1 - rx0] = ext_mask
    inpainted = cv2.inpaint(roi, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    out[ry0:ry1, rx0:rx1] = inpainted
    return out
