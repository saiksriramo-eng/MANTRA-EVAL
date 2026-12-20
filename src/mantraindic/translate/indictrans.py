"""IndicTrans2 (EN -> HI / TE) n-best translator."""

from __future__ import annotations

import torch

LANG_MAP = {
    "hi": "hin_Deva",
    "te": "tel_Telu",
    "en": "eng_Latn",
}


class IndicTransTranslator:
    """Lazy wrapper around AI4Bharat IndicTrans2 + IndicTransToolkit."""

    def __init__(
        self,
        model_name: str = "ai4bharat/indictrans2-en-indic-dist-200M",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tok = None
        self._model = None
        self._ip = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        try:
            from IndicTransToolkit.processor import IndicProcessor
        except ImportError:
            from mantraindic.translate._indic_processor import IndicProcessor

        self._tok = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name, trust_remote_code=True
        ).to(self.device)
        self._model.eval()
        self._ip = IndicProcessor(inference=True)

    def translate_nbest(
        self,
        sentences: list[str],
        tgt_lang: str,
        n_best: int = 5,
        max_length: int = 64,
        batch_size: int = 16,
    ) -> list[list[str]]:
        """Translate a list of English sentences into tgt_lang ('hi' or 'te').

        Returns a list of n_best candidate lists, one per input sentence.
        """
        if not sentences:
            return []
        self._ensure_loaded()
        assert self._tok is not None and self._model is not None and self._ip is not None

        tgt_code = LANG_MAP.get(tgt_lang, tgt_lang)
        results: list[list[str]] = []
        num_beams = max(n_best, 5)

        for start in range(0, len(sentences), batch_size):
            chunk = sentences[start : start + batch_size]
            batch = self._ip.preprocess_batch(
                chunk, src_lang="eng_Latn", tgt_lang=tgt_code
            )
            # Replicate placeholder maps when num_return_sequences > 1 so Queue.get() never deadlocks
            if n_best > 1 and hasattr(self._ip, "_placeholder_entity_maps"):
                q = self._ip._placeholder_entity_maps
                orig_maps = list(q.queue)
                q.queue.clear()
                for m in orig_maps:
                    for _ in range(n_best):
                        q.put(dict(m))

            inputs = self._tok(
                batch,
                truncation=True,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
            ).to(self.device)

            with torch.no_grad():
                generated = self._model.generate(
                    **inputs,
                    use_cache=True,
                    min_length=0,
                    max_length=max_length,
                    num_beams=num_beams,
                    num_return_sequences=n_best,
                )

            decoded = self._tok.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )
            post = self._ip.postprocess_batch(decoded, lang=tgt_code)

            for i in range(len(chunk)):
                cands = post[i * n_best : (i + 1) * n_best]
                seen: set[str] = set()
                uniq: list[str] = []
                for c in cands:
                    c_clean = c.strip()
                    if c_clean and c_clean not in seen:
                        seen.add(c_clean)
                        uniq.append(c_clean)
                results.append(uniq)

        return results
