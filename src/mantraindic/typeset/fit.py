"""Binary-search font-size fitting for bubble fit_rect."""

from __future__ import annotations

from dataclasses import dataclass

from mantraindic.typeset import Layout, Renderer


@dataclass
class FitResult:
    """Result of fitting text into fit_rect."""

    font_px: int
    lines: list[str]
    overflow: bool
    backend: str
    required_width: float
    required_height: float
    layout: Layout


def find_best_fit(
    text: str,
    lang: str,
    fit_rect: tuple[int, int, int, int],
    renderer: Renderer,
    min_font_px: int = 11,
    max_font_px: int = 40,
    line_height: float = 1.45,
) -> FitResult:
    """Binary search for largest integer font_px in [min_font_px, max_font_px] that fits."""
    box_w = max(1, fit_rect[2] - fit_rect[0])
    box_h = max(1, fit_rect[3] - fit_rect[1])

    if not text.strip():
        empty = Layout(lines=[], line_widths=[], max_line_width=0.0, total_height=0.0, font_px=min_font_px)
        return FitResult(
            font_px=min_font_px,
            lines=[],
            overflow=False,
            backend=renderer.backend_name,
            required_width=0.0,
            required_height=0.0,
            layout=empty,
        )

    lo, hi = min_font_px, max_font_px
    best_layout: Layout | None = None

    while lo <= hi:
        mid = (lo + hi) // 2
        layout = renderer.measure(text, lang=lang, font_px=mid, max_width=box_w, line_height=line_height)
        fits = layout.max_line_width <= box_w and layout.total_height <= box_h
        if fits:
            best_layout = layout
            lo = mid + 1
        else:
            hi = mid - 1

    if best_layout is not None:
        return FitResult(
            font_px=best_layout.font_px,
            lines=best_layout.lines,
            overflow=False,
            backend=renderer.backend_name,
            required_width=best_layout.max_line_width,
            required_height=best_layout.total_height,
            layout=best_layout,
        )

    # Overflow at min_font_px
    min_layout = renderer.measure(
        text, lang=lang, font_px=min_font_px, max_width=box_w, line_height=line_height
    )
    return FitResult(
        font_px=min_font_px,
        lines=min_layout.lines,
        overflow=True,
        backend=renderer.backend_name,
        required_width=min_layout.max_line_width,
        required_height=min_layout.total_height,
        layout=min_layout,
    )
