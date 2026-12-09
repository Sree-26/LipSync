"""Cleaning up the raw all-caps model output, optionally with a small local LLM (Ollama)."""
from __future__ import annotations

import json
import re
from typing import Optional


def basic_clean(raw: str) -> str:
    """ALL CAPS -> sentence case, fix the pronoun 'I', end with a full stop. No guessing about words."""
    text = re.sub(r"\s+", " ", raw or "").strip().lower()
    if not text:
        return ""
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), text)
    text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        text += "."
    return text


class LLMCorrector:
    """Asks a local Ollama model to repair obviously mis-read words and add punctuation.

    Optional. If Ollama or the model is missing, or anything fails, it falls back to basic_clean()
    and stores the reason in .last_error so the UI can say so.
    """

    PROMPT = (
        "You repair the output of a lip-reading system. The text is a rough, ALL-CAPS transcript of what a "
        "person silently said, so some words are wrong. Replace only words that clearly do not fit the sentence "
        "with the most plausible similar-looking word. Do not add or remove ideas, do not reword sentences. "
        "Fix capitalisation and punctuation. Reply with JSON only: {\"corrected_text\": \"...\"}"
    )

    def __init__(self, model: str = "qwen3:4b", host: Optional[str] = None):
        self.model = model
        self.host = host
        self.last_error: Optional[str] = None
        self._client = None

    def _get_client(self):
        if self._client is None:
            import ollama  # imported lazily so the base install does not need it
            self._client = ollama.Client(host=self.host) if self.host else ollama.Client()
        return self._client

    def correct(self, raw: str) -> str:
        self.last_error = None
        if not raw.strip():
            return ""
        try:
            resp = self._get_client().chat(
                model=self.model,
                messages=[{"role": "system", "content": self.PROMPT},
                          {"role": "user", "content": f"Transcript: {raw}"}],
                format="json",
                options={"temperature": 0},
            )
            content = resp["message"]["content"]
            m = re.search(r"\{.*\}", content, flags=re.S)
            text = json.loads(m.group(0))["corrected_text"] if m else ""
            text = re.sub(r"\s+", " ", str(text)).strip()
            if not text:
                raise ValueError("empty answer from model")
            if text[-1] not in ".?!":
                text += "."
            return text
        except Exception as e:  # noqa: BLE001 - any failure should degrade gracefully
            self.last_error = f"{type(e).__name__}: {str(e)[:120]}"
            return basic_clean(raw)
