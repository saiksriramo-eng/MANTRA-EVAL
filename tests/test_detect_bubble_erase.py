"""Tests for Stage 1 matching, Stage 2 bubble interior, and Stage 5 erasing."""

import cv2
import numpy as np

from mantraindic.bubble import bubble_proxy_ok, estimate_bubble_interior
from mantraindic.detect import centre_hit_recall, compute_iou, match_boxes
from mantraindic.erase import erase_region


def test_iou_and_matching():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    preds = [(0, 0, 10, 10), (50, 50, 60, 60)]
    gts = [(1, 1, 10, 10), (100, 100, 120, 120)]
    pairs, un_p, un_g = match_boxes(preds, gts, iou_threshold=0.5)
    assert len(pairs) == 1
    assert pairs[0][0] == 0 and pairs[0][1] == 0
    assert un_p == [1]
    assert un_g == [1]
    assert centre_hit_recall(preds, gts) == 0.5


def test_bubble_interior_synthetic_ellipse():
    img = np.full((300, 300, 3), 30, dtype=np.uint8)
    cv2.ellipse(img, (150, 150), (80, 60), 0, 0, 360, (255, 255, 255), -1)
    # Dark text inside bubble
    cv2.rectangle(img, (130, 120), (170, 180), (0, 0, 0), -1)

    res = estimate_bubble_interior(img, (125, 115, 175, 185))
    assert res.kind == "bubble"
    fx0, fy0, fx1, fy1 = res.fit_rect
    assert fx0 < 150 < fx1 and fy0 < 150 < fy1
    assert bubble_proxy_ok(res.fit_rect, (125, 115, 175, 185))


def test_bubble_interior_busy_and_fullpage_rejected():
    # Busy dark background -> free_text
    rng = np.random.default_rng(42)
    busy = rng.integers(0, 150, size=(200, 200, 3), dtype=np.uint8)
    res_busy = estimate_bubble_interior(busy, (60, 60, 120, 120))
    assert res_busy.kind == "free_text"

    # Full-page white -> rejected -> free_text
    white = np.full((200, 200, 3), 255, dtype=np.uint8)
    res_white = estimate_bubble_interior(white, (60, 60, 120, 120))
    assert res_white.kind == "free_text"


def test_erase_region_preserves_outside_and_clears_text():
    img = np.full((300, 300, 3), 40, dtype=np.uint8)
    cv2.ellipse(img, (150, 150), (80, 60), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(img, (135, 130), (165, 170), (0, 0, 0), -1)

    box = (130, 125, 170, 175)
    interior = estimate_bubble_interior(img, box)
    erased = erase_region(img, box, interior)

    # Inside the box, dark text pixels should be gone
    assert np.min(erased[135:170, 135:165]) > 200
    # Outside the box, artwork pixels must be unchanged
    assert np.array_equal(erased[:50, :50], img[:50, :50])


def test_erase_region_clipped_vertical_dash():
    img = np.full((200, 140, 3), 230, dtype=np.uint8)
    # Vertical dash extending from y=30 (above box y0=45) into box y=45..80
    cv2.line(img, (70, 30), (70, 80), (15, 15, 15), 3)
    # Panel border far above at y=5 should remain untouched
    cv2.line(img, (0, 5), (139, 5), (0, 0, 0), 3)

    box = (55, 45, 85, 150)
    interior = estimate_bubble_interior(img, box)
    erased = erase_region(img, box, interior)

    assert np.min(erased[30:80, 68:73]) > 180
    assert np.min(erased[4:7, 10:130]) < 30


def test_free_text_erase_preserves_nearby_line_art():
    # Halftone screentone / gradient artwork with dark drawing line right beside text_mask
    img = np.full((220, 220, 3), 185, dtype=np.uint8)
    img[::4, ::4] = 240  # halftone texture
    # Dark vertical character line-art inside text bounding box at x=88
    cv2.line(img, (88, 50), (88, 160), (15, 15, 15), 2)
    # Dark text column at x=112..120 (inside text_mask)
    cv2.rectangle(img, (112, 70), (120, 140), (10, 10, 10), -1)

    box = (80, 60, 140, 150)
    tm = np.zeros((90, 60), dtype=np.uint8)
    tm[10:80, 32:40] = 255  # covers only text pixels, NOT character line at x=88 (col 8)

    interior = estimate_bubble_interior(img, box, text_mask=tm)
    assert interior.kind == "free_text"

    erased = erase_region(img, box, interior, text_mask=tm)
    # Text area was erased (>140), while nearby drawing line at x=88 remains dark/sharp (<40)
    assert float(np.mean(erased[75:135, 113:119])) > 140
    assert np.min(erased[75:135, 87:90]) < 40


def test_merged_bubble_separates_siblings_and_clamps_panel_border():
    img = np.full((240, 300, 3), 40, dtype=np.uint8)
    # Double merged white speech bubble with two dialogue columns
    cv2.ellipse(img, (105, 120), (65, 55), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (195, 120), (65, 55), 0, 0, 360, (255, 255, 255), -1)
    box_left = (85, 85, 125, 155)
    box_right = (175, 85, 215, 155)
    cv2.rectangle(img, (95, 95), (115, 145), (0, 0, 0), -1)
    cv2.rectangle(img, (185, 95), (205, 145), (0, 0, 0), -1)

    inter_l = estimate_bubble_interior(img, box_left, exclude_boxes=[box_right])
    inter_r = estimate_bubble_interior(img, box_right, exclude_boxes=[box_left])
    assert inter_l.kind == "bubble" and inter_r.kind == "bubble"
    assert inter_l.fit_rect[2] <= box_right[0]
    assert inter_r.fit_rect[0] >= box_left[2]

    # Free-text near black panel border at y=50 must not expand across y=50
    panel = np.full((200, 200, 3), 170, dtype=np.uint8)
    cv2.line(panel, (10, 50), (190, 50), (10, 10, 10), 4)
    inter_ft = estimate_bubble_interior(panel, (70, 56, 120, 130))
    assert inter_ft.kind == "free_text"
    assert inter_ft.fit_rect[1] >= 50

    # Adjacent slanted free-text columns where sibling contains cx must still separate
    col_l = estimate_bubble_interior(panel, (66, 70, 119, 160), exclude_boxes=[(95, 65, 142, 155)])
    col_r = estimate_bubble_interior(panel, (95, 65, 142, 155), exclude_boxes=[(66, 70, 119, 160)])
    assert col_l.fit_rect[2] <= col_r.fit_rect[0]
