"""Stage 2: Classical deterministic bubble interior estimation and fit_rect search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass
class BubbleInterior:
    """Estimated usable interior for typesetting."""

    interior_polygon: np.ndarray  # Nx2 int32 points
    fit_rect: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    kind: Literal["bubble", "free_text", "unknown"]
    confidence: float


def _grow_fit_rect(
    valid_mask: np.ndarray,
    cx: int,
    cy: int,
    fallback_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Grow an axis-aligned rectangle around (cx, cy) inside valid_mask."""
    h, w = valid_mask.shape
    cx = max(0, min(cx, w - 1))
    cy = max(0, min(cy, h - 1))
    if valid_mask[cy, cx] == 0:
        return fallback_box

    x0 = x1 = cx
    y0 = y1 = cy

    # Expand symmetrically first so fit_rect stays centered on the bubble,
    # then allow limited asymmetric expansion when one side hits a margin.
    changed = True
    while changed:
        changed = False
        can_l = x0 > 0 and np.all(valid_mask[y0 : y1 + 1, x0 - 1])
        can_r = x1 < w - 1 and np.all(valid_mask[y0 : y1 + 1, x1 + 1])
        if can_l and can_r:
            x0 -= 1
            x1 += 1
            changed = True
        elif can_l and (cx - x0) < max(24, int(3.0 * (x1 - cx + 1))):
            x0 -= 1
            changed = True
        elif can_r and (x1 - cx) < max(24, int(3.0 * (cx - x0 + 1))):
            x1 += 1
            changed = True

        can_u = y0 > 0 and np.all(valid_mask[y0 - 1, x0 : x1 + 1])
        can_d = y1 < h - 1 and np.all(valid_mask[y1 + 1, x0 : x1 + 1])
        if can_u and can_d:
            y0 -= 1
            y1 += 1
            changed = True
        elif can_u and (cy - y0) < max(24, int(3.0 * (y1 - cy + 1))):
            y0 -= 1
            changed = True
        elif can_d and (y1 - cy) < max(24, int(3.0 * (cy - y0 + 1))):
            y1 += 1
            changed = True

    return (x0, y0, x1 + 1, y1 + 1)


def _grow_width_first(
    valid_mask: np.ndarray,
    cx: int,
    cy: int,
    target_w: int,
    fallback_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Expand horizontally first around (cx, cy) up to target_w before growing vertically."""
    h, w = valid_mask.shape
    cx = max(0, min(cx, w - 1))
    cy = max(0, min(cy, h - 1))
    if valid_mask[cy, cx] == 0:
        return fallback_box

    x0 = x1 = cx
    y0 = y1 = cy
    # Grow a small vertical core first (at least 18px) or expand horizontally first on row cy
    while (x1 - x0 + 1) < target_w:
        grew = False
        if x0 > 0 and valid_mask[cy, x0 - 1]:
            x0 -= 1
            grew = True
        if x1 < w - 1 and valid_mask[cy, x1 + 1]:
            x1 += 1
            grew = True
        if not grew:
            break

    # Now expand vertically while preserving width (retreat width only if <= 8px tall)
    changed = True
    while changed:
        changed = False
        if y0 > 0 and np.all(valid_mask[y0 - 1, x0 : x1 + 1]):
            y0 -= 1
            changed = True
        if y1 < h - 1 and np.all(valid_mask[y1 + 1, x0 : x1 + 1]):
            y1 += 1
            changed = True
    return (x0, y0, x1 + 1, y1 + 1)


def _expand_box(
    box: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    ratio: float,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    bw = x1 - x0
    bh = y1 - y0
    dx = int(round(bw * ratio))
    dy = int(round(bh * ratio))
    return (
        max(0, x0 - dx),
        max(0, y0 - dy),
        min(img_w, x1 + dx),
        min(img_h, y1 + dy),
    )


def _clamp_box_to_panel_borders(
    gray: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    exp_xyxy: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Clamp expanded free_text box so it does not cross solid dark panel frames."""
    x0, y0, x1, y1 = box_xyxy
    ex0, ey0, ex1, ey1 = exp_xyxy
    dark = gray < 65

    for y in range(y0 - 1, ey0 - 1, -1):
        if float(dark[y, x0:x1].mean()) >= 0.70:
            ey0 = min(y0, y + 4)
            break
    for y in range(y1, ey1):
        if float(dark[y, x0:x1].mean()) >= 0.70:
            ey1 = max(y1, y - 4)
            break
    for x in range(x0 - 1, ex0 - 1, -1):
        if float(dark[y0:y1, x].mean()) >= 0.70:
            ex0 = min(x0, x + 4)
            break
    for x in range(x1, ex1):
        if float(dark[y0:y1, x].mean()) >= 0.70:
            ex1 = max(x1, x - 4)
            break
    return (ex0, ey0, max(ex0 + 8, ex1), max(ey0 + 8, ey1))


def estimate_bubble_interior(
    image: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    text_mask: np.ndarray | None = None,
    bright_threshold: int = 200,
    safety_margin_ratio: float = 0.06,
    free_text_expand_ratio: float = 0.25,
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
) -> BubbleInterior:
    """Estimate bubble interior polygon and largest inscribed fit_rect."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    img_h, img_w = gray.shape
    x0, y0, x1, y1 = box_xyxy
    x0 = max(0, min(x0, img_w - 1))
    y0 = max(0, min(y0, img_h - 1))
    x1 = max(x0 + 1, min(x1, img_w))
    y1 = max(y0 + 1, min(y1, img_h))
    box_area = max(1, (x1 - x0) * (y1 - y0))
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2

    def _free_text_fallback() -> BubbleInterior:
        exp = _expand_box((x0, y0, x1, y1), img_w, img_h, free_text_expand_ratio)
        exp = _clamp_box_to_panel_borders(gray, (x0, y0, x1, y1), exp)
        if exclude_boxes:
            ex0, ey0, ex1, ey1 = exp
            for sx0, sy0, sx1, sy1 in exclude_boxes:
                ix0, iy0 = max(x0, sx0), max(y0, sy0)
                ix1, iy1 = min(x1, sx1), min(y1, sy1)
                inter_area = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                s_area = max(1, (sx1 - sx0) * (sy1 - sy0))
                if inter_area >= 0.7 * min(box_area, s_area):
                    continue
                sib_exp = _expand_box((sx0, sy0, sx1, sy1), img_w, img_h, free_text_expand_ratio)
                if min(ex1, sib_exp[2]) > max(ex0, sib_exp[0]) and min(ey1, sib_exp[3]) > max(ey0, sib_exp[1]):
                    scx, scy = (sx0 + sx1) // 2, (sy0 + sy1) // 2
                    if abs(scx - cx) >= abs(scy - cy):
                        mid_x = (cx + scx) // 2
                        if scx > cx:
                            if sx0 > x1:
                                ex1 = min(ex1, max(x1, mid_x - 2))
                            elif (mid_x - 2) - x0 >= 24 and x1 - (mid_x - 2) <= 30:
                                ex1 = min(ex1, mid_x - 2)
                            else:
                                ex1 = min(ex1, x1)
                        elif scx < cx:
                            if sx1 < x0:
                                ex0 = max(ex0, min(x0, mid_x + 2))
                            elif x1 - (mid_x + 2) >= 24 and (mid_x + 2) - x0 <= 30:
                                ex0 = max(ex0, mid_x + 2)
                            else:
                                ex0 = max(ex0, x0)
                    else:
                        mid_y = (cy + scy) // 2
                        if scy > cy:
                            if sy0 > y1:
                                ey1 = min(ey1, max(y1, mid_y - 2))
                            elif (mid_y - 2) - y0 >= 24 and y1 - (mid_y - 2) <= 30:
                                ey1 = min(ey1, mid_y - 2)
                            else:
                                ey1 = min(ey1, y1)
                        elif scy < cy:
                            if sy1 < y0:
                                ey0 = max(ey0, min(y0, mid_y + 2))
                            elif y1 - (mid_y + 2) >= 24 and (mid_y + 2) - y0 <= 30:
                                ey0 = max(ey0, mid_y + 2)
                            else:
                                ey0 = max(ey0, y0)
            exp = (ex0, ey0, max(ex0 + 8, ex1), max(ey0 + 8, ey1))
        poly = np.array(
            [[exp[0], exp[1]], [exp[2], exp[1]], [exp[2], exp[3]], [exp[0], exp[3]]],
            dtype=np.int32,
        )
        return BubbleInterior(
            interior_polygon=poly,
            fit_rect=exp,
            kind="free_text",
            confidence=0.3,
        )

    # Free text over screentone, gradients, or artwork has textured/dark non-text background
    if text_mask is not None and text_mask.shape == (y1 - y0, x1 - x0) and np.any(text_mask > 127):
        bg_roi = gray[y0:y1, x0:x1][text_mask <= 127]
        if bg_roi.size >= 20 and (float(np.std(bg_roi)) > 20.0 or float(np.median(bg_roi)) < 190.0):
            return _free_text_fallback()

    bw = (gray > bright_threshold).astype(np.uint8)

    # Remove text strokes inside the region box so they do not split the bubble
    if text_mask is not None and text_mask.shape == (y1 - y0, x1 - x0):
        bw[y0:y1, x0:x1] = np.where(text_mask > 127, 1, bw[y0:y1, x0:x1])
    roi = bw[y0:y1, x0:x1]
    bw[y0:y1, x0:x1] = cv2.morphologyEx(
        roi, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )

    _num_labels, labels = cv2.connectedComponents(bw)
    lab = int(labels[cy, cx])
    if lab == 0:
        box_labels = labels[y0:y1, x0:x1]
        nz = box_labels[box_labels > 0]
        if nz.size > 0:
            vals, counts = np.unique(nz, return_counts=True)
            lab = int(vals[int(np.argmax(counts))])

    if lab == 0:
        return _free_text_fallback()

    comp = (labels == lab).astype(np.uint8)
    comp_area = int(comp.sum())

    # Reject if component is basically the page (> 45% of page) or smaller than half the box
    if comp_area > 0.45 * gray.size or comp_area < 0.5 * box_area:
        return _free_text_fallback()

    # Fill holes in the connected component
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _free_text_fallback()

    main_contour = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, [main_contour], -1, 1, thickness=cv2.FILLED)

    # Check post-fill area to catch open bubbles that leak into page gutters/panels
    filled_area = int(filled.sum())
    if filled_area > 0.32 * gray.size or (
        filled_area > 0.15 * gray.size and filled_area > 9.0 * box_area
    ):
        return _free_text_fallback()

    if filled_area > 12.0 * box_area:
        dil3 = cv2.dilate(filled, np.ones((7, 7), np.uint8))
        ring = (dil3 > 0) & (filled == 0)
        if np.any(ring) and float((gray[ring] < 140).mean()) < 0.28:
            return _free_text_fallback()

    # Simplify polygon slightly
    eps = 0.01 * cv2.arcLength(main_contour, True)
    approx = cv2.approxPolyDP(main_contour, eps, True).reshape(-1, 2).astype(np.int32)

    # Distance transform and safety margin (scale to text box & cap so leaked/large components don't over-erode)
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    bx, by, bw_px, bh_px = cv2.boundingRect(main_contour)
    margin_px = min(6.0, max(2.0, safety_margin_ratio * min(bw_px, bh_px, x1 - x0, y1 - y0)))
    valid_mask = (dist >= margin_px).astype(np.uint8)

    # Keep merged double-bubbles separated by masking sibling text boxes and Voronoi half-planes
    if exclude_boxes:
        yy, xx = np.ogrid[:img_h, :img_w]
        for sx0, sy0, sx1, sy1 in exclude_boxes:
            if sx0 <= cx <= sx1 and sy0 <= cy <= sy1:
                continue
            sx0_c, sy0_c = max(0, sx0 - 4), max(0, sy0 - 4)
            sx1_c, sy1_c = min(img_w, sx1 + 4), min(img_h, sy1 + 4)
            valid_mask[sy0_c:sy1_c, sx0_c:sx1_c] = 0
            scx = max(0, min(img_w - 1, (sx0 + sx1) // 2))
            scy = max(0, min(img_h - 1, (sy0 + sy1) // 2))
            if filled[scy, scx] > 0:
                closer_to_other = ((xx - scx) ** 2 + (yy - scy) ** 2) <= (
                    (xx - cx) ** 2 + (yy - cy) ** 2 + 16
                )
                valid_mask[closer_to_other] = 0
        # Always keep self box valid where bubble mask itself is valid
        self_valid = (dist >= margin_px).astype(np.uint8)
        valid_mask[y0:y1, x0:x1] = np.maximum(valid_mask[y0:y1, x0:x1], self_valid[y0:y1, x0:x1])

    seed_x, seed_y = cx, cy
    if valid_mask[seed_y, seed_x] == 0:
        roi_dist = dist[y0:y1, x0:x1]
        if roi_dist.size > 0 and float(roi_dist.max()) >= margin_px:
            ry, rx = np.unravel_index(int(np.argmax(roi_dist)), roi_dist.shape)
            seed_x, seed_y = x0 + int(rx), y0 + int(ry)

    fit_rect = _grow_fit_rect(valid_mask, seed_x, seed_y, (x0, y0, x1, y1))
    fit_w = fit_rect[2] - fit_rect[0]
    fit_h = fit_rect[3] - fit_rect[1]
    if fit_w < 60 and fit_h > 2 * fit_w:
        # Try shifting seed slightly up/down inside box_xyxy to avoid a single narrow pinch row
        best_alt = fit_rect
        for frac in (0.3, 0.4, 0.6, 0.7):
            ay = y0 + int(frac * (y1 - y0))
            if valid_mask[ay, seed_x]:
                alt = _grow_width_first(valid_mask, seed_x, ay, min(90, max(64, (x1 - x0) + 12)), fit_rect)
                aw, ah = alt[2] - alt[0], alt[3] - alt[1]
                if aw > (best_alt[2] - best_alt[0]) and aw * ah >= 0.5 * box_area and ah >= 36:
                    best_alt = alt
        fit_rect = best_alt
        fit_w = fit_rect[2] - fit_rect[0]
        fit_h = fit_rect[3] - fit_rect[1]
    if fit_w < 12 or fit_h < 12:
        return _free_text_fallback()

    return BubbleInterior(
        interior_polygon=approx,
        fit_rect=fit_rect,
        kind="bubble",
        confidence=0.85,
    )


def bubble_proxy_ok(
    fit_rect: tuple[int, int, int, int],
    gt_box: tuple[int, int, int, int],
) -> bool:
    """Proxy metric: fit_rect contains GT centre and area is within 0.5x to 8x of GT."""
    fx0, fy0, fx1, fy1 = fit_rect
    gx0, gy0, gx1, gy1 = gt_box
    cx = 0.5 * (gx0 + gx1)
    cy = 0.5 * (gy0 + gy1)
    if not (fx0 <= cx <= fx1 and fy0 <= cy <= fy1):
        return False
    f_area = max(0, fx1 - fx0) * max(0, fy1 - fy0)
    g_area = max(1, (gx1 - gx0) * (gy1 - gy0))
    ratio = f_area / g_area
    return 0.5 <= ratio <= 8.0
