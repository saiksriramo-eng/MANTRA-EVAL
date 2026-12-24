"""Track C: Fit-aware n-best candidate selection."""

from __future__ import annotations

from dataclasses import dataclass

import regex

from mantraindic.typeset.fit import FitResult, find_best_fit

_SCRIPT_NAMES = {
    "hi": "Devanagari",
    "te": "Telugu",
    "en": "Latin",
}


def is_target_script_pure(text: str, lang: str) -> bool:
    """Return True if text contains no foreign-script letters or orphan Indic vowel marks."""
    script = _SCRIPT_NAMES.get(lang)
    if not script or not text:
        return True
    if regex.search(rf"[^\p{{{script}}}\p{{P}}\p{{Z}}\p{{N}}\u200c\u200d]", text):
        return False
    # Reject orphan combining/spacing vowel signs or virama at start of a word (renders as dotted circle)
    if lang in {"hi", "te"} and regex.search(r"(?:^|[\s\p{P}])[\p{Mn}\p{Mc}]", text):
        return False
    return True


@dataclass
class SelectionResult:
    """Chosen candidate and its typesetting fit result."""

    text: str
    chosen_rank: int
    fit: FitResult


def select_candidate(
    candidates: list[str],
    lang: str,
    fit_rect: tuple[int, int, int, int],
    renderer: object,
    min_font_px: int = 11,
    max_font_px: int = 40,
    line_height: float = 1.45,
) -> SelectionResult:
    """Pick the first script-pure candidate that fits at >= min_font_px.

    If none fits, pick the candidate with the smallest required area at min_font_px
    and return with overflow=True.
    """
    if not candidates:
        empty_fit = find_best_fit(
            "",
            lang=lang,
            fit_rect=fit_rect,
            renderer=renderer,
            min_font_px=min_font_px,
            max_font_px=max_font_px,
            line_height=line_height,
        )
        return SelectionResult(text="", chosen_rank=0, fit=empty_fit)

    indexed = [(rank, c) for rank, c in enumerate(candidates)]
    pure_indexed = [(rank, c) for rank, c in indexed if is_target_script_pure(c, lang)]
    pool = pure_indexed if pure_indexed else indexed

    box_w = max(1, fit_rect[2] - fit_rect[0])
    box_h = max(1, fit_rect[3] - fit_rect[1])

    fallback_rank = pool[0][0]
    fallback_text = pool[0][1]
    fallback_fit: FitResult | None = None
    smallest_area = float("inf")

    for rank, cand in pool:
        fit = find_best_fit(
            cand,
            lang=lang,
            fit_rect=fit_rect,
            renderer=renderer,
            min_font_px=min_font_px,
            max_font_px=max_font_px,
            line_height=line_height,
        )
        if not fit.overflow:
            return SelectionResult(text=cand, chosen_rank=rank, fit=fit)

        req_area = fit.required_width * fit.required_height
        if req_area < smallest_area:
            smallest_area = req_area
            fallback_rank = rank
            fallback_text = cand
            fallback_fit = fit

    assert fallback_fit is not None
    # Ensure overflow flag is set if box was exceeded
    if fallback_fit.required_width > box_w or fallback_fit.required_height > box_h:
        fallback_fit.overflow = True
    return SelectionResult(
        text=fallback_text,
        chosen_rank=fallback_rank,
        fit=fallback_fit,
    )
