"""Local HTTP demo server with showcase gallery, live pipeline runner, and metrics."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import mimetypes
import os
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from PIL import Image

from mantraindic.config import load_config
from mantraindic.data import PageRecord, load_dataset
from mantraindic.detect import compute_iou
from mantraindic.ocr import compute_cer, normalize_ja

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class DemoService:
    """State and business logic for the MantraIndic local demo server."""

    def __init__(
        self,
        config_path: str | Path = "configs/default.yaml",
        pipeline_factory: Callable[[dict[str, Any]], Any] | None = None,
        backtranslate_fn: Callable[[str, str], dict[str, str]] | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.cfg = load_config(self.config_path)
        self.root_dir = Path.cwd().resolve()
        self.outputs_dir = Path(self.cfg["paths"]["outputs"]).resolve()
        self.work_dir = Path(self.cfg["paths"]["work"]).resolve()
        self.dataset_dir = Path(self.cfg["paths"]["dataset"]).resolve()
        self._pipeline_factory = pipeline_factory
        self._backtranslate_fn = backtranslate_fn
        self._bt_llm: Any | None = None
        self._bt_cache: dict[tuple[str, str], dict[str, str]] = {}
        self._pipeline: Any | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mantra-pipe")
        self._run_lock = threading.Lock()

        self._pages: list[PageRecord] = []
        self._pages_by_id: dict[str, PageRecord] = {}
        if self.dataset_dir.exists():
            try:
                self._pages = load_dataset(self.dataset_dir)
                self._pages_by_id = {p.page_id: p for p in self._pages}
            except FileNotFoundError:
                self._pages = []
                self._pages_by_id = {}

    def close(self) -> None:
        """Shutdown worker thread and close Playwright browser cleanly."""
        if self._pipeline is not None:
            def _close_pipe() -> None:
                if self._pipeline is not None and hasattr(self._pipeline, "renderer"):
                    r = self._pipeline.renderer
                    if hasattr(r, "close"):
                        r.close()
                self._pipeline = None

            try:
                self._executor.submit(_close_pipe).result(timeout=10)
            except Exception:
                pass
        self._executor.shutdown(wait=False)

    def _get_or_create_pipeline(self) -> Any:
        if self._pipeline is None:
            if self._pipeline_factory is not None:
                self._pipeline = self._pipeline_factory(self.cfg)
            else:
                import copy
                import torch
                from mantraindic.pipeline import MantraPipeline

                live_cfg = copy.deepcopy(self.cfg)
                if not torch.cuda.is_available():
                    cpu_sz = live_cfg.get("detect", {}).get("live_cpu_input_size")
                    if cpu_sz:
                        live_cfg["detect"]["input_size"] = int(cpu_sz)
                self._pipeline = MantraPipeline(live_cfg)
        return self._pipeline

    def _is_detect_cached(self, page_id: str) -> bool:
        safe = page_id.replace(":", "_")
        det_dir = self.work_dir / "detect"
        return (det_dir / f"{safe}.json").exists() and (det_dir / f"{safe}_mask.png").exists()

    def _image_dimensions(self, path: Path) -> tuple[int, int]:
        try:
            with Image.open(path) as im:
                return im.size
        except Exception:
            return (0, 0)

    def _attach_gt_en(self, page_id: str, regions: list[dict[str, Any]]) -> None:
        """Attach matched OpenMantra ground-truth English text to region dicts if available."""
        orig_page = self._pages_by_id.get(page_id)
        if not orig_page or not orig_page.regions:
            return
        for reg in regions:
            if reg.get("gt_en"):
                continue
            box = reg.get("box")
            if not box or len(box) != 4:
                continue
            b_tup = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            cx = 0.5 * (b_tup[0] + b_tup[2])
            cy = 0.5 * (b_tup[1] + b_tup[3])
            best_gt = None
            best_iou = 0.0
            for gt in orig_page.regions:
                iou = compute_iou(b_tup, gt.box_xyxy)
                gx0, gy0, gx1, gy1 = gt.box_xyxy
                in_gt = gx0 <= cx <= gx1 and gy0 <= cy <= gy1
                score = iou + (0.05 if in_gt else 0.0)
                if score > best_iou and (iou >= 0.05 or in_gt):
                    best_iou = score
                    best_gt = gt
            if best_gt is not None and best_gt.text_en:
                reg["gt_en"] = best_gt.text_en

    def verify_backtranslation(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Independently back-translate target Indic text to English + Japanese."""
        lang = str(payload.get("lang", "")).lower().strip()
        if lang not in {"hi", "te"}:
            raise ValueError("lang must be 'hi' or 'te'")
        text_target = str(payload.get("text_target", "")).strip()
        if not text_target:
            raise ValueError("text_target is required")

        key = (lang, text_target)
        if key in self._bt_cache:
            return {**self._bt_cache[key], "lang": lang, "text_target": text_target, "cached": True}

        if self._backtranslate_fn is not None:
            res = self._backtranslate_fn(text_target, lang)
        else:
            llm = getattr(self._pipeline, "llm", None) if self._pipeline is not None else None
            if llm is None:
                if self._bt_llm is None:
                    from mantraindic.translate.llm import LlmTranslator

                    self._bt_llm = LlmTranslator(
                        model_name=self.cfg.get("translate", {}).get("llm_model", "gemini-3.5-flash-lite"),
                        characters_path=self.cfg.get("paths", {}).get("characters", "configs/characters.yaml"),
                    )
                llm = self._bt_llm
            res = llm.backtranslate_to_en_ja(text_target, lang)

        clean = {"en": str(res.get("en", "")).strip(), "ja": str(res.get("ja", "")).strip()}
        self._bt_cache[key] = clean
        return {**clean, "lang": lang, "text_target": text_target, "cached": False}

    def get_showcase_items(self) -> list[dict[str, Any]]:
        """Collect pre-rendered side-by-side showcase pages from phase4_demo, e2e_non_oracle, and phase3_demo."""
        items: list[dict[str, Any]] = []
        seen_pages: set[str] = set()

        for folder_name in ("phase4_demo", "e2e_non_oracle", "phase3_demo"):
            demo_dir = self.outputs_dir / folder_name
            if not demo_dir.exists():
                continue
            by_page: dict[str, dict[str, Any]] = {}
            for jf in sorted(demo_dir.glob("*.json")):
                try:
                    data = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                pid = data.get("page")
                lang = data.get("lang")
                if not pid or lang not in {"hi", "te"}:
                    continue
                safe = pid.replace(":", "_")
                png_path = demo_dir / f"{safe}_{lang}.png"
                if not png_path.exists():
                    continue
                entry = by_page.setdefault(
                    pid,
                    {
                        "page_id": pid,
                        "book_title": pid.split(":")[0] if ":" in pid else folder_name,
                        "source": folder_name,
                        "langs": {},
                    },
                )
                entry["langs"][lang] = {
                    "image_url": f"/api/image?scope={folder_name}&file={png_path.name}",
                    "data": data,
                }
                self._attach_gt_en(pid, data.get("regions", []))

            for pid, entry in by_page.items():
                if pid in seen_pages:
                    continue
                seen_pages.add(pid)
                orig_page = self._pages_by_id.get(pid)
                orig_url = f"/api/image?scope=dataset&page={pid}" if orig_page else ""
                w, h = (
                    self._image_dimensions(orig_page.image_path)
                    if orig_page
                    else (0, 0)
                )
                if (w == 0 or h == 0) and entry["langs"]:
                    first_lang = next(iter(entry["langs"].keys()))
                    safe = pid.replace(":", "_")
                    w, h = self._image_dimensions(demo_dir / f"{safe}_{first_lang}.png")
                entry["width"] = w
                entry["height"] = h
                entry["original_url"] = orig_url
                items.append(entry)

        items.sort(key=lambda it: str(it.get("page_id", "")))
        return items

    def get_benchmarks(self) -> dict[str, Any]:
        """Load verified metrics tables from outputs/metrics/ for the Benchmarks tab."""
        metrics_dir = self.outputs_dir / "metrics"
        hi_oracle = _read_csv_rows(metrics_dir / "translate_summary_hi.csv")
        te_oracle = _read_csv_rows(metrics_dir / "translate_summary_te.csv")
        hi_ocr = _read_csv_rows(metrics_dir / "translate_summary_hi_ocr.csv")
        te_ocr = _read_csv_rows(metrics_dir / "translate_summary_te_ocr.csv")

        ocr_folds: list[dict[str, Any]] = []
        all_p: list[str] = []
        all_r: list[str] = []
        tot_exact = 0
        for f_idx in range(5):
            rows = _read_csv_rows(metrics_dir / f"ocr_{f_idx}.csv")
            if not rows:
                continue
            ps = [r["pred_ja"] for r in rows if normalize_ja(r.get("gt_ja", ""))]
            rs = [r["gt_ja"] for r in rows if normalize_ja(r.get("gt_ja", ""))]
            ex = sum(1 for p, r in zip(ps, rs) if normalize_ja(p) == normalize_ja(r))
            ocr_folds.append(
                {
                    "fold": f_idx,
                    "regions": len(rs),
                    "cer": round(compute_cer(ps, rs), 4) if rs else 0.0,
                    "exact_rate": round(ex / len(rs), 4) if rs else 0.0,
                }
            )
            all_p.extend(ps)
            all_r.extend(rs)
            tot_exact += ex

        ocr_summary = {
            "total_regions": len(all_r),
            "cer": round(compute_cer(all_p, all_r), 4) if all_r else 0.0,
            "exact_rate": round(tot_exact / len(all_r), 4) if all_r else 0.0,
            "folds": ocr_folds,
        }

        detect_folds: list[dict[str, Any]] = []
        for f_idx in range(5):
            dp = metrics_dir / f"detect_{f_idx}.json"
            if dp.exists():
                try:
                    detect_folds.append(json.loads(dp.read_text(encoding="utf-8")))
                except Exception:
                    pass

        detect_summary: dict[str, Any] = {}
        ds_path = metrics_dir / "detect_5fold_summary.json"
        if ds_path.exists():
            try:
                detect_summary = json.loads(ds_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        e2e_summary: dict[str, Any] = {}
        e2e_path = metrics_dir / "e2e_non_oracle_summary.json"
        if e2e_path.exists():
            try:
                e2e_summary = json.loads(e2e_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        return {
            "translate": {
                "hi_oracle": hi_oracle,
                "te_oracle": te_oracle,
                "hi_ocr": hi_ocr,
                "te_ocr": te_ocr,
            },
            "ocr": ocr_summary,
            "detect": detect_folds,
            "detect_summary": detect_summary,
            "e2e": e2e_summary,
            "ablations": [
                {"stage": "Phase 2 Baseline", "bubble_proxy": "63.50%", "hi_fit": "96.00% (19px)", "te_fit": "88.89% (15px)", "hi_chrf": "27.810", "te_chrf": "27.666"},
                {"stage": "Exp 1: Margin cap <=10px", "bubble_proxy": "75.52%", "hi_fit": "98.22% (20px)", "te_fit": "92.44% (16px)", "hi_chrf": "28.386", "te_chrf": "28.429"},
                {"stage": "Exp 2: 9x9 close + 3x grow", "bubble_proxy": "80.06%", "hi_fit": "99.56% (22px)", "te_fit": "94.22% (17px)", "hi_chrf": "28.787", "te_chrf": "28.558"},
                {"stage": "Exp 3: Script-purity guard", "bubble_proxy": "80.06%", "hi_fit": "99.56% (22px)", "te_fit": "94.67% (17px)", "hi_chrf": "28.852", "te_chrf": "29.373"},
                {"stage": "Exp 4: Mask close + <=6px cap", "bubble_proxy": "90.17%", "hi_fit": "100.00% (23px)", "te_fit": "98.67% (18px)", "hi_chrf": "28.647", "te_chrf": "29.596"},
                {"stage": "Exp 5: n_best=5 + tight hint", "bubble_proxy": "90.17%", "hi_fit": "100.00% (23px)", "te_fit": "100.00% (19px)", "hi_chrf": "28.647", "te_chrf": "29.588"},
                {"stage": "Final Non-Oracle (--no-oracle-ja)", "bubble_proxy": "90.17%", "hi_fit": "100.00% (24px)", "te_fit": "99.56% (18px)", "hi_chrf": "27.860", "te_chrf": "28.379"},
                {"stage": "Exp 7: Artwork-safe (1,592 reg)", "bubble_proxy": "95.82%", "hi_fit": "99.49% E2E (21px)", "te_fit": "98.47% E2E (17px)", "hi_chrf": "100% pure", "te_chrf": "100% pure"},
            ],
        }

    def get_bootstrap_payload(self) -> dict[str, Any]:
        """Return initial state for the frontend SPA."""
        showcase = self.get_showcase_items()
        demo_by_book: dict[str, list[str]] = {}
        for item in showcase:
            demo_by_book.setdefault(item["book_title"], []).append(item["page_id"])

        pages_meta = [
            {
                "page_id": p.page_id,
                "book_title": p.book_title,
                "page_index": p.page_index,
                "region_count": len(p.regions),
                "detect_cached": self._is_detect_cached(p.page_id),
            }
            for p in self._pages
        ]
        books = sorted({p.book_title for p in self._pages})

        by_book: dict[str, list[PageRecord]] = {}
        for p in self._pages:
            by_book.setdefault(p.book_title, []).append(p)

        book_cards = []
        for b in books:
            ps = by_book[b]
            cover_page = ps[0]
            book_cards.append(
                {
                    "book_title": b,
                    "display_title": b.replace("_", " ").title(),
                    "cover_url": f"/api/image?scope=dataset&page={cover_page.page_id}",
                    "cover_page_id": cover_page.page_id,
                    "page_count": len(ps),
                    "region_count": sum(len(x.regions) for x in ps),
                    "cached_count": sum(1 for x in ps if self._is_detect_cached(x.page_id)),
                    "demo_pages": demo_by_book.get(b, []),
                }
            )

        return {
            "llm_model": self.cfg.get("translate", {}).get("llm_model", "gemini-3.5-flash-lite"),
            "gemini_available": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "books": books,
            "book_cards": book_cards,
            "pages": pages_meta,
            "showcase": showcase,
            "benchmarks": self.get_benchmarks(),
        }

    def resolve_image_path(self, scope: str, filename: str = "", page_id: str = "") -> Path | None:
        """Safely resolve an allowed image path for GET /api/image."""
        if scope == "dataset":
            rec = self._pages_by_id.get(page_id)
            return rec.image_path if rec and rec.image_path.exists() else None

        allowed_dirs = {
            "phase4_demo": self.outputs_dir / "phase4_demo",
            "e2e_non_oracle": self.outputs_dir / "e2e_non_oracle",
            "phase3_demo": self.outputs_dir / "phase3_demo",
            "demo_live": self.outputs_dir / "demo_live",
            "uploads": self.work_dir / "demo_uploads",
        }
        base = allowed_dirs.get(scope)
        if base is None or not filename:
            return None
        safe_name = Path(filename).name
        if safe_name != filename or safe_name.startswith("."):
            return None
        candidate = (base / safe_name).resolve()
        if base.resolve() not in candidate.parents or not candidate.exists():
            return None
        return candidate

    def run_live(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run MantraPipeline on an OpenMantra page or uploaded image."""
        lang_req = str(payload.get("lang", "both")).lower()
        if lang_req not in {"hi", "te", "both"}:
            raise ValueError("lang must be 'hi', 'te', or 'both'")
        langs = ["hi", "te"] if lang_req == "both" else [lang_req]

        system = str(payload.get("system", "S2")).upper()
        if system not in {"S1", "S2", "S3"}:
            raise ValueError("system must be 'S1', 'S2', or 'S3'")

        oracle_boxes = bool(payload.get("oracle_boxes", False))
        oracle_ja = bool(payload.get("oracle_ja", False))

        image_b64 = payload.get("image_base64")
        if image_b64:
            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            raw_bytes = base64.b64decode(image_b64)
            digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
            upload_dir = self.work_dir / "demo_uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            upload_path = upload_dir / f"upload_{digest}.png"
            if not upload_path.exists():
                upload_path.write_bytes(raw_bytes)
                # Normalize valid image to PNG
                with Image.open(upload_path) as im:
                    im.convert("RGB").save(upload_path, format="PNG")
            page_rec = PageRecord(
                page_id=f"upload:{digest}",
                book_title="custom_upload",
                page_index=0,
                image_path=upload_path,
                regions=[],
            )
            orig_url = f"/api/image?scope=uploads&file={upload_path.name}"
            oracle_boxes = False
            oracle_ja = False
        else:
            page_id = str(payload.get("page_id", "")).strip()
            if not page_id or page_id not in self._pages_by_id:
                raise KeyError(f"Page not found: {page_id}")
            page_rec = self._pages_by_id[page_id]
            orig_url = f"/api/image?scope=dataset&page={page_id}"

        out_dir = self.outputs_dir / "demo_live"
        out_dir.mkdir(parents=True, exist_ok=True)

        def _execute_on_worker() -> dict[str, Any]:
            pipe = self._get_or_create_pipeline()
            results_by_lang: dict[str, Any] = {}
            safe = page_rec.page_id.replace(":", "_")
            for lg in langs:
                res = pipe.run_page(
                    page_rec,
                    lang=lg,
                    system=system,
                    out_dir=out_dir,
                    oracle_boxes=oracle_boxes,
                    oracle_ja=oracle_ja,
                )
                results_by_lang[lg] = {
                    "image_url": f"/api/image?scope=demo_live&file={safe}_{lg}.png&t={int(os.path.getmtime(out_dir / f'{safe}_{lg}.png') * 1000)}",
                    "data": res,
                }
                self._attach_gt_en(page_rec.page_id, res.get("regions", []))
            return results_by_lang

        with self._run_lock:
            results_by_lang = self._executor.submit(_execute_on_worker).result()

        w, h = self._image_dimensions(page_rec.image_path)
        return {
            "page_id": page_rec.page_id,
            "book_title": page_rec.book_title,
            "width": w,
            "height": h,
            "original_url": orig_url,
            "langs": results_by_lang,
        }


def create_demo_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: str | Path = "configs/default.yaml",
    service: DemoService | None = None,
) -> tuple[ThreadingHTTPServer, DemoService]:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    svc = service or DemoService(config_path=config_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: Any) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                index_file = STATIC_DIR / "index.html"
                if not index_file.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI missing"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    index_file.read_bytes(),
                )
                return

            if parsed.path == "/favicon.ico":
                svg = (
                    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
                    "<rect width='32' height='32' rx='6' fill='#e50914'/>"
                    "<text x='16' y='22' text-anchor='middle' font-size='18' font-weight='bold' fill='#fff' font-family='sans-serif'>M</text>"
                    "</svg>"
                ).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, "image/svg+xml", svg)
                return

            if parsed.path == "/api/bootstrap":
                self._send_json(HTTPStatus.OK, svc.get_bootstrap_payload())
                return

            if parsed.path == "/api/image":
                qs = parse_qs(parsed.query)
                scope = qs.get("scope", [""])[0]
                filename = qs.get("file", [""])[0]
                page_id = qs.get("page", [""])[0]
                img_path = svc.resolve_image_path(scope=scope, filename=filename, page_id=page_id)
                if img_path is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Image not found"})
                    return
                ctype, _ = mimetypes.guess_type(str(img_path))
                self._send_bytes(
                    HTTPStatus.OK,
                    ctype or "application/octet-stream",
                    img_path.read_bytes(),
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in {"/api/run", "/api/verify"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 25 * 1024 * 1024:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid payload size"})
                    return
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Payload must be a JSON object")
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Bad JSON: {exc}"})
                return

            try:
                res = (
                    svc.verify_backtranslation(payload)
                    if parsed.path == "/api/verify"
                    else svc.run_live(payload)
                )
                self._send_json(HTTPStatus.OK, res)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    return server, svc


def run_demo_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: str | Path = "configs/default.yaml",
    open_browser: bool = True,
) -> None:
    """Start the blocking demo HTTP server and optionally open the browser."""
    server, svc = create_demo_server(host=host, port=port, config_path=config_path)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"MantraIndic Demo UI running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        svc.close()
