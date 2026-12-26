"""LLM translation stage (JA -> EN and direct JA -> HI/TE) with strict JSON contract."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import yaml


def load_characters_config(path: str | Path = "configs/characters.yaml") -> dict[str, Any]:
    """Load owner-written character glossary and register config."""
    p = Path(path)
    if not p.exists():
        return {"books": {}}
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {"books": {}}


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model response, stripping markdown code fences if present."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)
    data = json.loads(text)
    if not isinstance(data, dict) or "candidates" not in data:
        raise ValueError("JSON missing required 'candidates' key")
    if not isinstance(data["candidates"], list):
        raise ValueError("'candidates' must be a list")
    return data


def check_glossary_compliance(
    source_ja: str,
    target_text: str,
    glossary: dict[str, str],
) -> list[str]:
    """Return list of glossary source terms present in source_ja but missing in target_text."""
    violations: list[str] = []
    for ja_term, expected_target in glossary.items():
        if ja_term and ja_term in source_ja:
            if expected_target and expected_target not in target_text:
                violations.append(f"{ja_term}->{expected_target}")
    return violations


class LlmTranslator:
    """Configurable LLM translator using google-genai."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        prompts_dir: str | Path = "configs/prompts",
        characters_path: str | Path = "configs/characters.yaml",
        client: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.prompts_dir = Path(prompts_dir)
        self.characters = load_characters_config(characters_path)
        self._client = client

    @property
    def available(self) -> bool:
        return self._client is not None or bool(os.environ.get("GEMINI_API_KEY", "").strip())

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client()
        return self._client

    def _book_glossary(self, book_title: str, lang: str) -> tuple[dict[str, str], str]:
        book_cfg = self.characters.get("books", {}).get(book_title, {})
        glossary: dict[str, str] = {}
        char_regs: list[str] = []
        for ch in book_cfg.get("characters", []):
            ja = (ch.get("name_ja") or "").strip()
            en = (ch.get("name_en") or "").strip()
            tgt = (ch.get(f"name_{lang}") or en).strip()
            key = ja or en
            if key and tgt:
                glossary[key] = tgt
            reg = (ch.get("register") or "").strip()
            if reg and key:
                char_regs.append(f"{key}={reg}")
        for term, mapping in book_cfg.get("glossary", {}).items():
            if isinstance(mapping, dict) and lang in mapping:
                glossary[term] = mapping[lang]
        register = book_cfg.get("default_register", "natural manga dialogue")
        hon = book_cfg.get("honorifics_policy", "")
        if hon:
            register = f"{register}; honorifics={hon}"
        if char_regs:
            register = f"{register}; characters: {', '.join(char_regs)}"
        return glossary, register

    def _call_json(self, prompt: str, region_id: str) -> tuple[list[str], str]:
        import time

        client = self._get_client()
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                parsed = _extract_json_object(resp.text or "")
                cands = [str(c).strip() for c in parsed["candidates"] if str(c).strip()]
                return cands, str(parsed.get("notes", ""))
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "429" in msg or "503" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(4.0 * (attempt + 1))
                elif attempt >= 1:
                    break
        return [], f"translate_failed: {last_err}"

    def translate_ja_to_en(
        self,
        region_id: str,
        book_title: str,
        text_ja: str,
        context_prev: list[str],
        context_next: list[str],
        n_best: int = 3,
    ) -> tuple[list[str], str]:
        tmpl = (self.prompts_dir / "ja_to_en.txt").read_text(encoding="utf-8")
        glossary, register = self._book_glossary(book_title, "en")
        prompt = tmpl.format(
            region_id=region_id,
            n_best=n_best,
            register=register,
            glossary=json.dumps(glossary, ensure_ascii=False),
            context_prev="\n".join(context_prev) or "(none)",
            text_ja=text_ja,
            context_next="\n".join(context_next) or "(none)",
        )
        return self._call_json(prompt, region_id)

    def translate_ja_to_en_batch(
        self,
        items: list[dict[str, Any]],
    ) -> dict[str, str]:
        """Batch-translate multiple Japanese lines to concise English in one JSON call.

        Each item has keys: region_id, book_title, text_ja.
        Returns {region_id: english_text}.
        """
        import time

        if not items:
            return {}
        # Group glossary by book
        gloss_by_book: dict[str, dict[str, str]] = {}
        for it in items:
            b = it["book_title"]
            if b not in gloss_by_book:
                g, _ = self._book_glossary(b, "en")
                gloss_by_book[b] = g
        payload = [
            {"region_id": it["region_id"], "text_ja": it["text_ja"]}
            for it in items
        ]
        prompt = (
            "Translate each Japanese manga dialogue line into natural, concise English.\n"
            "Keep names/terms per the glossaries. Output ONLY valid JSON mapping region_id -> English string.\n"
            f"Glossaries: {json.dumps(gloss_by_book, ensure_ascii=False)}\n"
            f"Lines: {json.dumps(payload, ensure_ascii=False)}\n"
        )
        client = self._get_client()
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                text = (resp.text or "").strip()
                m = re.search(r"\{.*\}", text, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        return {str(k): str(v).strip() for k, v in parsed.items() if str(v).strip()}
            except Exception as exc:
                msg = str(exc)
                if "429" in msg or "503" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(5.0 * (attempt + 1))
                elif attempt >= 1:
                    break
        return {}

    def translate_ja_to_indic(
        self,
        region_id: str,
        book_title: str,
        text_ja: str,
        tgt_lang: str,
        context_prev: list[str],
        context_next: list[str],
        n_best: int = 3,
        max_words_hint: int = 12,
        punctuation_policy: str = "Use manga dialogue punctuation (!, ?) rather than formal danda",
    ) -> tuple[list[str], str]:
        tmpl = (self.prompts_dir / "ja_to_indic.txt").read_text(encoding="utf-8")
        lang_names = {"hi": ("Hindi", "hin_Deva"), "te": ("Telugu", "tel_Telu")}
        lang_name, lang_code = lang_names[tgt_lang]
        glossary, register = self._book_glossary(book_title, tgt_lang)
        prompt = tmpl.format(
            target_lang_name=lang_name,
            target_lang_code=lang_code,
            region_id=region_id,
            register=register,
            max_words_hint=max_words_hint,
            punctuation_policy=punctuation_policy,
            n_best=n_best,
            glossary=json.dumps(glossary, ensure_ascii=False),
            context_prev="\n".join(context_prev) or "(none)",
            text_ja=text_ja,
            context_next="\n".join(context_next) or "(none)",
        )
        cands, notes = self._call_json(prompt, region_id)
        if cands:
            from mantraindic.translate.select import is_target_script_pure

            pure = [c for c in cands if is_target_script_pure(c, tgt_lang)]
            for attempt_idx in range(2):
                if pure:
                    return pure, notes
                retry_prompt = (
                    prompt
                    + f"\n\nCRITICAL (retry {attempt_idx + 1}): Previous candidates contained wrong-script, "
                    + f"untranslated Japanese, or broken leading vowel marks. Rewrite strictly in valid {lang_name} ({lang_code}) script only."
                )
                retry_cands, retry_notes = self._call_json(retry_prompt, region_id)
                retry_pure = [c for c in retry_cands if is_target_script_pure(c, tgt_lang)]
                if retry_pure:
                    return retry_pure, retry_notes
                if retry_cands:
                    cands, notes = retry_cands, retry_notes
                    pure = retry_pure
        return cands, notes

    def backtranslate_to_en_ja(
        self,
        text_target: str,
        src_lang: str,
    ) -> dict[str, str]:
        """Independently back-translate HI/TE text into English and Japanese for verification."""
        import time

        lang_names = {"hi": "Hindi", "te": "Telugu"}
        if src_lang not in lang_names:
            raise ValueError("src_lang must be 'hi' or 'te'")
        clean_text = text_target.strip()
        if not clean_text:
            return {"en": "", "ja": ""}

        lang_name = lang_names[src_lang]
        prompt = (
            f"You are an independent translation verifier. Translate ONLY this {lang_name} manga "
            "dialogue line faithfully into concise natural English and natural Japanese without "
            "guessing external context.\n"
            'Output ONLY valid JSON: {"en": "...", "ja": "..."}\n'
            f"Text: {clean_text}"
        )
        client = self._get_client()
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                raw = (resp.text or "").strip()
                m = re.search(r"\{.*\}", raw, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    return {
                        "en": str(parsed.get("en", "")).strip(),
                        "ja": str(parsed.get("ja", "")).strip(),
                    }
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "429" in msg or "503" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(3.0 * (attempt + 1))
                elif attempt >= 1:
                    break
        raise RuntimeError(f"Back-translation failed: {last_err}")
