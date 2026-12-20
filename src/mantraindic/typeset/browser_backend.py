"""Playwright Chromium typesetting backend (HarfBuzz reference renderer)."""

from __future__ import annotations

import html
import io
from pathlib import Path

from PIL import Image

from mantraindic.typeset import Layout, wrap_words_by_measure


class PlaywrightBrowserRenderer:
    """Reference typesetting backend using headless Chromium (HarfBuzz)."""

    backend_name = "playwright_chromium"

    def __init__(self, fonts_dir: str | Path, font_map: dict[str, str]) -> None:
        self.fonts_dir = Path(fonts_dir).resolve()
        self.font_map = font_map
        self._pw = None
        self._browser = None
        self._page = None

    def _ensure_browser(self) -> None:
        if self._page is not None:
            return
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(channel="chromium", headless=True)
        self._page = self._browser.new_page(viewport={"width": 1200, "height": 800})

        font_rules = []
        for lang, filename in self.font_map.items():
            fpath = (self.fonts_dir / filename).resolve()
            if not fpath.exists():
                raise FileNotFoundError(f"Font file not found: {fpath}")
            uri = fpath.as_uri()
            font_rules.append(
                f"@font-face {{ font-family: 'MantraFont_{lang}'; src: url('{uri}'); }}"
            )
        css = "\n".join(font_rules)
        self._page.set_content(
            f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head>"
            "<body style='margin:0;padding:0;background:transparent;'>"
            "<span id='probe' style='position:absolute;white-space:nowrap;visibility:hidden;'></span>"
            "<div id='box'></div></body></html>"
        )

    def close(self) -> None:
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._pw is not None:
            self._pw.stop()
            self._pw = None
        self._page = None

    def measure_line(self, line: str, lang: str, font_px: int) -> float:
        self._ensure_browser()
        assert self._page is not None
        width = self._page.evaluate(
            """([text, lang, px]) => {
                const el = document.getElementById('probe');
                el.style.fontFamily = `MantraFont_${lang}, sans-serif`;
                el.style.fontSize = `${px}px`;
                el.setAttribute('lang', lang);
                el.textContent = text;
                return el.getBoundingClientRect().width;
            }""",
            [line, lang, font_px],
        )
        return float(width)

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
        w = max(1, box_width)
        h = max(1, box_height)
        if not layout.lines:
            return Image.new("RGBA", (w, h), (0, 0, 0, 0))
        self._ensure_browser()
        assert self._page is not None
        r, g, b, a = color
        rgba_css = f"rgba({r},{g},{b},{a / 255.0:.3f})"
        lines_html = "<br>".join(html.escape(line) for line in layout.lines)
        self._page.evaluate(
            """([linesHtml, lang, px, lh, w, h, col, outline]) => {
                const box = document.getElementById('box');
                box.setAttribute('lang', lang);
                box.style.width = `${w}px`;
                box.style.height = `${h}px`;
                box.style.display = 'flex';
                box.style.alignItems = 'center';
                box.style.justifyContent = 'center';
                box.style.textAlign = 'center';
                box.style.whiteSpace = 'nowrap';
                box.style.overflow = 'visible';
                box.style.fontFamily = `MantraFont_${lang}, sans-serif`;
                box.style.fontSize = `${px}px`;
                box.style.lineHeight = `${lh}`;
                box.style.color = col;
                if (outline) {
                    const sw = Math.max(2, Math.round(px * 0.18));
                    box.style.webkitTextStroke = `${sw}px white`;
                    box.style.paintOrder = 'stroke fill';
                } else {
                    box.style.webkitTextStroke = '';
                    box.style.paintOrder = '';
                }
                box.innerHTML = `<div id='inner'>${linesHtml}</div>`;
                const inner = document.getElementById('inner');
                const rect = inner.getBoundingClientRect();
                const finalW = Math.max(w, Math.ceil(rect.width) + 4);
                const finalH = Math.max(h, Math.ceil(rect.height) + 4);
                box.style.width = `${finalW}px`;
                box.style.height = `${finalH}px`;
            }""",
            [lines_html, lang, layout.font_px, line_height, w, h, rgba_css, outline],
        )
        png_bytes = self._page.locator("#box").screenshot(omit_background=True)
        return Image.open(io.BytesIO(png_bytes)).convert("RGBA")
