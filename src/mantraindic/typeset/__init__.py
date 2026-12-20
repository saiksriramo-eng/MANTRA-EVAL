"""Stage 6: Indic typesetting with Pillow+raqm and Playwright Chromium backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, features


@dataclass
class Layout:
    """Measured line layout for a given font size and max width."""

    lines: list[str]
    line_widths: list[float]
    max_line_width: float
    total_height: float
    font_px: int


class Renderer(Protocol):
    """Typesetting backend interface."""

    backend_name: str

    def measure_line(self, line: str, lang: str, font_px: int) -> float: ...

    def measure(
        self, text: str, lang: str, font_px: int, max_width: int, line_height: float = 1.45
    ) -> Layout: ...

    def draw(
        self,
        layout: Layout,
        lang: str,
        box_width: int,
        box_height: int,
        line_height: float = 1.45,
        color: tuple[int, int, int, int] = (0, 0, 0, 255),
        outline: bool = False,
    ) -> Image.Image: ...


def wrap_words_by_measure(
    text: str,
    measure_fn: callable,
    max_width: int,
) -> tuple[list[str], list[float]]:
    """Wrap text on spaces only (never mid-word) using measure_fn(line) -> float."""
    words = text.split()
    if not words:
        return [], []
    lines: list[str] = []
    cur = ""
    for w in words:
        candidate = f"{cur} {w}".strip() if cur else w
        if cur and measure_fn(candidate) > max_width:
            lines.append(cur)
            cur = w
        else:
            cur = candidate
    if cur:
        lines.append(cur)
    widths = [float(measure_fn(line)) for line in lines]
    return lines, widths


def create_renderer(
    fonts_dir: str | Path,
    font_map: dict[str, str],
    backend: str = "auto",
) -> Renderer:
    """Instantiate the requested typesetting backend.

    Fails loudly if 'raqm' is explicitly requested but libraqm is unavailable.
    """
    from mantraindic.typeset.browser_backend import PlaywrightBrowserRenderer
    from mantraindic.typeset.pillow_backend import PillowRaqmRenderer

    has_raqm = bool(features.check("raqm"))
    if backend == "raqm":
        if not has_raqm:
            raise RuntimeError(
                "libraqm is not available in Pillow (PIL.features.check('raqm') == False). "
                "Cannot use 'raqm' backend without risking broken Indic shaping."
            )
        return PillowRaqmRenderer(fonts_dir=fonts_dir, font_map=font_map)
    if backend == "browser":
        return PlaywrightBrowserRenderer(fonts_dir=fonts_dir, font_map=font_map)
    if backend == "auto":
        if has_raqm:
            return PillowRaqmRenderer(fonts_dir=fonts_dir, font_map=font_map)
        return PlaywrightBrowserRenderer(fonts_dir=fonts_dir, font_map=font_map)
    raise ValueError(f"Unknown typeset backend: {backend}")
