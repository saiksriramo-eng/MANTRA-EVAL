"""Pillow + libraqm typesetting backend."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

from mantraindic.typeset import Layout, wrap_words_by_measure


class PillowRaqmRenderer:
    """Typesetting backend using Pillow with RAQM (HarfBuzz + FriBiDi)."""

    backend_name = "pillow_raqm"

    def __init__(self, fonts_dir: str | Path, font_map: dict[str, str]) -> None:
        if not features.check("raqm"):
            raise RuntimeError(
                "Pillow libraqm is missing (PIL.features.check('raqm') is False)."
            )
        self.fonts_dir = Path(fonts_dir)
        self.font_map = font_map
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, lang: str, font_px: int) -> ImageFont.FreeTypeFont:
        key = (lang, font_px)
        if key not in self._font_cache:
            font_file = self.font_map[lang]
            font_path = self.fonts_dir / font_file
            if not font_path.exists():
                raise FileNotFoundError(f"Font file not found: {font_path}")
            self._font_cache[key] = ImageFont.truetype(
                str(font_path),
                size=font_px,
                layout_engine=ImageFont.Layout.RAQM,
            )
        return self._font_cache[key]

    def measure_line(self, line: str, lang: str, font_px: int) -> float:
        font = self._get_font(lang, font_px)
        return float(font.getlength(line))

    def measure(
        self,
        text: str,
        lang: str,
        font_px: int,
        max_width: int,
        line_height: float = 1.45,
    ) -> Layout:
        lines, widths = wrap_words_by_measure(
            text, lambda s: self.measure_line(s, lang, font_px), max_width
        )
        max_w = max(widths) if widths else 0.0
        total_h = len(lines) * font_px * line_height
        return Layout(
            lines=lines,
            line_widths=widths,
            max_line_width=max_w,
            total_height=total_h,
            font_px=font_px,
        )

    def draw(
        self,
        layout: Layout,
        lang: str,
        box_width: int,
        box_height: int,
        line_height: float = 1.45,
        color: tuple[int, int, int, int] = (0, 0, 0, 255),
        outline: bool = False,
    ) -> Image.Image:
        canvas = Image.new("RGBA", (max(1, box_width), max(1, box_height)), (0, 0, 0, 0))
        if not layout.lines:
            return canvas
        draw = ImageDraw.Draw(canvas)
        font = self._get_font(lang, layout.font_px)
        step_y = layout.font_px * line_height
        start_y = max(0.0, (box_height - layout.total_height) / 2.0)

        for idx, (line, lw) in enumerate(zip(layout.lines, layout.line_widths)):
            x = max(0.0, (box_width - lw) / 2.0)
            y = start_y + idx * step_y
            draw.text((x, y), line, font=font, fill=color)
        return canvas
