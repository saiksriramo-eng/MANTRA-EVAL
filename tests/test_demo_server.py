"""Tests for the MantraIndic local Demo Web UI server."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from mantraindic.demo.server import DemoService, create_demo_server


class _FakePipeline:
    def __init__(self, _cfg: dict) -> None:
        self.closed = False

    def run_page(
        self,
        page,
        lang: str = "hi",
        system: str = "S2",
        out_dir: str | Path = "outputs/demo_live",
        oracle_boxes: bool = False,
        oracle_ja: bool = False,
    ) -> dict:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        safe = page.page_id.replace(":", "_")
        img_file = out_path / f"{safe}_{lang}.png"
        Image.new("RGB", (120, 160), (245, 245, 245)).save(img_file, format="PNG")
        return {
            "page": page.page_id,
            "lang": lang,
            "system": system,
            "oracle_boxes": oracle_boxes,
            "regions": [
                {
                    "region_id": f"{page.page_id}:det_000",
                    "box": [10, 10, 80, 60],
                    "fit_rect": [12, 12, 78, 58],
                    "interior_kind": "bubble",
                    "text_ja": "テスト",
                    "text_en": "",
                    "text_target": "परीक्षण" if lang == "hi" else "పరీక్ష",
                    "candidates": ["परीक्षण"] if lang == "hi" else ["పరీక్ష"],
                    "chosen_rank": 0,
                    "font_px": 20,
                    "overflow": False,
                    "failure_codes": [],
                    "timings_ms": {"detect": 1.0, "ocr": 2.0, "translate": 3.0, "typeset": 4.0},
                }
            ],
        }


def test_demo_server_routes_and_live_run(tmp_path: Path, monkeypatch) -> None:
    # Build minimal isolated workspace
    (tmp_path / "configs").mkdir()
    (tmp_path / "data" / "raw" / "open-mantra-dataset" / "images").mkdir(parents=True)
    img_path = tmp_path / "data" / "raw" / "open-mantra-dataset" / "images" / "p0.jpg"
    Image.new("RGB", (120, 160), (255, 255, 255)).save(img_path, format="JPEG")
    (tmp_path / "data" / "raw" / "open-mantra-dataset" / "annotation.json").write_text(
        json.dumps(
            [
                {
                    "book_title": "demo_book",
                    "pages": [
                        {
                            "page_index": 0,
                            "image_paths": {"ja": "images/p0.jpg"},
                            "text": [
                                {"x": 10, "y": 10, "w": 50, "h": 40, "text_ja": "テスト", "text_en": "Test"}
                            ],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "configs" / "default.yaml"
    cfg_path.write_text(
        f"""
paths:
  dataset: {tmp_path.as_posix()}/data/raw/open-mantra-dataset
  outputs: {tmp_path.as_posix()}/outputs
  work: {tmp_path.as_posix()}/data/work
translate:
  llm_model: gemini-3.5-flash-lite
""",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    svc = DemoService(
        config_path=cfg_path,
        pipeline_factory=lambda c: _FakePipeline(c),
        backtranslate_fn=lambda text, lang: {
            "en": f"Back-EN({lang}): {text}",
            "ja": f"逆翻訳({lang})",
        },
    )
    server, svc = create_demo_server(host="127.0.0.1", port=0, service=svc)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        # 1. HTML index
        with opener.open(f"http://127.0.0.1:{port}/") as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "MantraIndic Demo Studio" in html

        # 2. Bootstrap JSON
        with opener.open(f"http://127.0.0.1:{port}/api/bootstrap") as r:
            assert r.status == 200
            bs = json.loads(r.read().decode("utf-8"))
            assert bs["books"] == ["demo_book"]
            assert len(bs["book_cards"]) == 1
            assert bs["book_cards"][0]["cover_page_id"] == "demo_book:000"
            assert len(bs["pages"]) == 1
            assert bs["pages"][0]["page_id"] == "demo_book:000"

        # 3. Path traversal rejection on /api/image
        try:
            opener.open(f"http://127.0.0.1:{port}/api/image?scope=demo_live&file=../secret.txt")
            raise AssertionError("Expected 404 for traversal")
        except urllib.error.HTTPError as e:
            assert e.code == 404

        # 4. Live run on dataset page
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run",
            data=json.dumps({"page_id": "demo_book:000", "lang": "both", "system": "S2"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req) as r:
            assert r.status == 200
            res = json.loads(r.read().decode("utf-8"))
            assert set(res["langs"].keys()) == {"hi", "te"}
            assert res["langs"]["hi"]["data"]["regions"][0]["text_target"] == "परीक्षण"

        # Fetch rendered PNG via returned URL
        hi_url = res["langs"]["hi"]["image_url"]
        with opener.open(f"http://127.0.0.1:{port}{hi_url}") as r:
            assert r.status == 200
            assert r.headers.get_content_type() == "image/png"

        # 5. Live run on uploaded base64 image
        buf = io.BytesIO()
        Image.new("RGB", (60, 80), (200, 200, 200)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req_up = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run",
            data=json.dumps({"image_base64": f"data:image/png;base64,{b64}", "lang": "te"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_up) as r:
            assert r.status == 200
            up_res = json.loads(r.read().decode("utf-8"))
            assert up_res["page_id"].startswith("upload:")
            assert set(up_res["langs"].keys()) == {"te"}

        # 6. Pre-rendered e2e_non_oracle showcase loading + gt_en matching
        e2e_dir = tmp_path / "outputs" / "e2e_non_oracle"
        e2e_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (120, 160), (240, 240, 240)).save(e2e_dir / "demo_book_000_hi.png")
        (e2e_dir / "demo_book_000_hi.json").write_text(
            json.dumps(
                {
                    "page": "demo_book:000",
                    "lang": "hi",
                    "system": "S2",
                    "regions": [
                        {"region_id": "demo_book:000:det_000", "box": [10, 10, 60, 50], "text_target": "परीक्षण"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        with opener.open(f"http://127.0.0.1:{port}/api/bootstrap") as r:
            bs2 = json.loads(r.read().decode("utf-8"))
            assert len(bs2["showcase"]) == 1
            assert bs2["showcase"][0]["langs"]["hi"]["data"]["regions"][0]["gt_en"] == "Test"
            sc_url = bs2["showcase"][0]["langs"]["hi"]["image_url"]
            assert "scope=e2e_non_oracle" in sc_url
        with opener.open(f"http://127.0.0.1:{port}{sc_url}") as r:
            assert r.status == 200
            assert r.headers.get_content_type() == "image/png"

        # 7. Back-translation verification endpoint (/api/verify + cache)
        req_bt = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/verify",
            data=json.dumps({"text_target": "परीक्षण", "lang": "hi"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_bt) as r:
            assert r.status == 200
            bt1 = json.loads(r.read().decode("utf-8"))
            assert bt1["en"] == "Back-EN(hi): परीक्षण"
            assert bt1["cached"] is False
        with opener.open(req_bt) as r:
            bt2 = json.loads(r.read().decode("utf-8"))
            assert bt2["cached"] is True
    finally:
        server.shutdown()
        server.server_close()
        svc.close()
