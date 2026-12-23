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

    # Only add clipped overflow strokes strictly outside the original box
    extra[iy0:iy1, ix0:ix1] = 0
    ext_mask = cv2.bitwise_or(ext_mask, extra)
    return (ex0, ey0, ex1, ey1), ext_mask


def _inpaint_preserving_screentone(roi_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint mask with Telea base while preserving local halftone screentone dots."""
    base_rgb = cv2.inpaint(roi_rgb, mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
    m_bool = mask > 0
    if not np.any(m_bool) or np.all(m_bool):
        return base_rgb

    ext = ~m_bool
    if int(ext.sum()) < 40:
        return base_rgb

    base_f = base_rgb.astype(np.float32)
    smooth = cv2.GaussianBlur(base_f, (9, 9), 0)
    detail = base_f - smooth
    base_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth_gray = cv2.GaussianBlur(base_gray, (9, 9), 0)

    gx = cv2.Sobel(base_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(base_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    near_edge = cv2.dilate((grad >= 85.0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    near_mask = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
    donor_ok = ext & (~near_edge) & (~near_mask)
    if int(donor_ok.sum()) < 30:
        return base_rgb

    h, w = mask.shape
    out = base_f.copy()
    ys, xs = np.where(m_bool)
    shifts = [
        (0, -12), (0, 12), (0, -20), (0, 20), (0, -28), (0, 28), (0, -40), (0, 40),
        (-12, 0), (12, 0), (-20, 0), (20, 0), (-28, 0), (28, 0),
        (-16, -16), (-16, 16), (16, -16), (16, 16),
    ]
    best_cost = np.full(len(ys), 1e9, dtype=np.float32)
    best_val = np.zeros((len(ys), 3), dtype=np.float32)
    target_l = smooth_gray[ys, xs]

    for dy, dx in shifts:
        ny = np.clip(ys + dy, 0, h - 1)
        nx = np.clip(xs + dx, 0, w - 1)
        valid = donor_ok[ny, nx]
        l_diff = np.abs(smooth_gray[ny, nx] - target_l)
        cost = np.where(valid & (l_diff < 25.0), l_diff + 0.15 * np.hypot(dy, dx), 1e9)
        better = cost < best_cost
        if np.any(better):
            best_cost[better] = cost[better]
            best_val[better] = out[ys[better], xs[better]] + detail[ny[better], nx[better]]

    apply = (best_cost < 1e8) & (target_l < 245.0) & (target_l > 20.0)
    if np.any(apply):
        ay, ax = ys[apply], xs[apply]
        out[ay, ax] = np.clip(best_val[apply], 0, 255)
    return out.astype(np.uint8)


def erase_region(
    image_rgb: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    interior: BubbleInterior,
    text_mask: np.ndarray | None = None,
    dilate_px: int = 3,
    bright_threshold: int = 200,
) -> np.ndarray:
    """Erase text strokes in-place on a copy of image_rgb for one region.

    For clean flat `bubble` regions: fills the dilated text mask with the median
    background color. For `free_text` or textured/illustrated regions: preserves
    surrounding artwork by avoiding global stroke subtraction over text_mask, keeping
    dilation tight, and preserving halftone screentone detail during inpainting.
    """
    out = image_rgb.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = box_xyxy
    x0 = max(0, min(x0, w - 1))
    y0 = max(0, min(y0, h - 1))
    x1 = max(x0 + 1, min(x1, w))
    y1 = max(y0 + 1, min(y1, h))

    roi_gray = cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    has_tm = text_mask is not None and text_mask.shape == (y1 - y0, x1 - x0) and bool(np.any(text_mask > 127))

    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [interior.interior_polygon], 255)
    box_poly = poly_mask[y0:y1, x0:x1]
    poly_area = int((poly_mask > 0).sum())

    is_flat_bubble = False
    if interior.kind == "bubble" and poly_area <= 0.32 * h * w:
        if has_tm:
            bg_roi = roi_gray[text_mask <= 127]
            if bg_roi.size < 20 or (float(np.std(bg_roi)) < 18.0 and float(np.median(bg_roi)) >= bright_threshold - 10):
                is_flat_bubble = True
        else:
            bg_px = out[y0:y1, x0:x1][(box_poly > 0) & (roi_gray >= bright_threshold)]
            if len(bg_px) >= 10 and float(np.std(bg_px)) < 8.0:
                is_flat_bubble = True

    full_gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

    if is_flat_bubble:
        local_mask = (roi_gray < bright_threshold).astype(np.uint8) * 255
        if has_tm:
            tm_bin = (text_mask > 127).astype(np.uint8) * 255
            local_bg = cv2.medianBlur(roi_gray, 15)
            stroke_mask = ((local_bg.astype(np.int16) - roi_gray.astype(np.int16)) > 45).astype(np.uint8) * 255
            safe_poly = cv2.erode(box_poly, np.ones((5, 5), np.uint8))
            local_mask = cv2.bitwise_or(tm_bin, cv2.bitwise_and(stroke_mask, safe_poly))

        (ex0, ey0, ex1, ey1), ext_mask = _collect_reading_axis_overflow(
            full_gray, (x0, y0, x1, y1), local_mask
        )
        if dilate_px > 0:
            kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
            ext_mask = cv2.dilate(ext_mask, kernel, iterations=1)

        ext_poly = poly_mask[ey0:ey1, ex0:ex1]
        bg_pixels = out[ey0:ey1, ex0:ex1][(ext_poly > 0) & (ext_mask == 0)]
        if len(bg_pixels) >= 10 and float(np.std(bg_pixels)) < 8.0:
            fill_color = np.median(bg_pixels, axis=0).astype(np.uint8)
            out[ey0:ey1, ex0:ex1][ext_mask > 0] = fill_color
            return out

    # Non-flat / free_text / artwork-preserving path
    if has_tm:
        local_mask = (text_mask > 127).astype(np.uint8) * 255
    else:
        local_bg = cv2.medianBlur(roi_gray, 15)
        local_mask = ((local_bg.astype(np.int16) - roi_gray.astype(np.int16)) > 45).astype(np.uint8) * 255

    (ex0, ey0, ex1, ey1), ext_mask = _collect_reading_axis_overflow(
        full_gray, (x0, y0, x1, y1), local_mask
    )

    pad = 40
    rx0, ry0 = max(0, ex0 - pad), max(0, ey0 - pad)
    rx1, ry1 = min(w, ex1 + pad), min(h, ey1 + pad)
    ext_gray = full_gray[ry0:ry1, rx0:rx1]

    tm_full = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    tm_full[ey0 - ry0 : ey1 - ry0, ex0 - rx0 : ex1 - rx0] = ext_mask

    art_dil = 1 if dilate_px > 0 else 0
    inpaint_mask = (
        cv2.dilate(tm_full, np.ones((art_dil * 2 + 1, art_dil * 2 + 1), np.uint8), iterations=1)
        if art_dil > 0
        else tm_full
    )
    if has_tm:
        outer_ring = (
            cv2.dilate(tm_full, np.ones((19, 19), np.uint8)) > 0
        ) & (cv2.dilate(tm_full, np.ones((7, 7), np.uint8)) == 0)
        med_outer = float(np.median(ext_gray[outer_ring])) if np.any(outer_ring) else 240.0
        # When exterior is shaded/screentone, step slightly past pure-white glyph halos
        # without ever expanding onto dark/mid-tone linework, skin, eyes, or hair.
        if med_outer < 225.0:
            near_halo = (cv2.dilate(tm_full, np.ones((9, 9), np.uint8)) > 0) & (ext_gray > 224)
            inpaint_mask = np.where((inpaint_mask > 0) | near_halo, 255, 0).astype(np.uint8)

    out[ry0:ry1, rx0:rx1] = _inpaint_preserving_screentone(
        out[ry0:ry1, rx0:rx1], inpaint_mask
    )
    return out
