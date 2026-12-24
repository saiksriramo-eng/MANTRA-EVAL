"""Tests for Stage 3 OCR helpers, Stage 4 translation helpers, and Stage 6 golden Indic strings."""

from pathlib import Path

import numpy as np
import pytest
import regex
from fontTools.ttLib import TTFont

from mantraindic.ocr import compute_cer, compute_ink_ratio, normalize_ja
from mantraindic.translate.llm import _extract_json_object, check_glossary_compliance
from mantraindic.translate.select import is_target_script_pure, select_candidate
from mantraindic.typeset.browser_backend import PlaywrightBrowserRenderer


def test_ocr_normalization_and_ink_gate():
    assert normalize_ja("　ハロー ワールド！ ") == "ハローワールド!"
    assert compute_cer(["テスト"], ["テスト"]) == 0.0
    blank = np.full((50, 50, 3), 255, dtype=np.uint8)
    assert compute_ink_ratio(blank) == 0.0


def test_llm_json_and_glossary():
    raw = '```json\n{"region_id": "b:001:000", "candidates": ["Hello!", "Hi!"], "notes": ""}\n```'
    parsed = _extract_json_object(raw)
    assert parsed["candidates"] == ["Hello!", "Hi!"]

    with pytest.raises(Exception):
        _extract_json_object("not json at all")

    violations = check_glossary_compliance("シオラが来た", "वह आ गई", {"シオラ": "सिओरा"})
    assert len(violations) == 1
    assert check_glossary_compliance("シオラが来た", "सिओरा आ गई", {"シオラ": "सिओरा"}) == []


def _font_covers_text(font_path: Path, text: str) -> list[str]:
    tt = TTFont(str(font_path))
    cmap = tt.getBestCmap() or {}
    missing = []
    for ch in text:
        if ch.isspace():
            continue
        if ord(ch) not in cmap:
            missing.append(ch)
    return missing


def test_golden_indic_strings_graphemes_and_font_coverage():
    golden = {
        "hi": (
            Path("assets/fonts/NotoSansDevanagari-Regular.ttf"),
            ["क्षत्रिय", "ज्ञान", "श्रीमान्", "प्रश्न?"],
        ),
        "te": (
            Path("assets/fonts/NotoSansTelugu-Regular.ttf"),
            ["క్ష", "స్త్రీ", "కృష్ణ", "తెలుగు"],
        ),
    }
    for lang, (font_path, strings) in golden.items():
        assert font_path.exists(), f"Missing font {font_path}"
        for s in strings:
            clusters = regex.findall(r"\X", s)
            assert len(clusters) <= len(s), f"Cluster count > codepoints for {s}"
            missing = _font_covers_text(font_path, s)
            assert not missing, f"Missing glyphs in {font_path} for {lang} '{s}': {missing}"


def test_browser_renderer_golden_and_select():
    fonts_dir = Path("assets/fonts")
    font_map = {
        "hi": "NotoSansDevanagari-Regular.ttf",
        "te": "NotoSansTelugu-Regular.ttf",
        "en": "NotoSans-Regular.ttf",
    }
    renderer = PlaywrightBrowserRenderer(fonts_dir=fonts_dir, font_map=font_map)
    try:
        sel = select_candidate(
            ["यह बहुत बड़ा वाक्य है जो छोटे बुलबुले में शायद न आए", "चलो!"],
            lang="hi",
            fit_rect=(0, 0, 80, 60),
            renderer=renderer,
            min_font_px=11,
            max_font_px=30,
        )
        assert sel.text == "चलो!"
        assert not sel.fit.overflow

        # Script purity: reject mixed-script hallucinations and orphan Indic vowel matras
        assert not is_target_script_pure("חלומות 的 రెక్కలు...", "te")
        assert not is_target_script_pure("सapनों के पंख...", "hi")
        assert not is_target_script_pure("ो, एउम...", "hi")
        assert not is_target_script_pure("…まあ、よかったのかなあ", "hi")
        assert not is_target_script_pure("ಜನದಟ್ಟಣೆಯ ಮಧ್ಯೆ ಜನ...", "te")
        assert is_target_script_pure("కలల రెక్కలు!", "te")
        sel_te = select_candidate(
            ["חלומות 的 రెక్కలు...", "కలల రెక్కలు"],
            lang="te",
            fit_rect=(0, 0, 200, 80),
            renderer=renderer,
            min_font_px=11,
            max_font_px=30,
        )
        assert sel_te.text == "కలల రెక్కలు"
        assert sel_te.chosen_rank == 1

        # Render Telugu golden string and verify non-empty RGBA output
        layout = renderer.measure("క్ష స్త్రీ కృష్ణ తెలుగు", lang="te", font_px=20, max_width=250)
        img = renderer.draw(layout, lang="te", box_width=250, box_height=60)
        arr = np.array(img)
        assert arr.shape == (60, 250, 4)
        assert int(arr[:, :, 3].sum()) > 0
    finally:
        renderer.close()
