from __future__ import annotations
from evaluation.wer import edit_distance, _norm


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate on whitespace-normalised, lower-cased text (spaces kept)."""
    ref, hyp = _norm(reference), _norm(hypothesis)
    if not ref:
        raise ValueError("Reference is empty; CER undefined.")
    return edit_distance(list(ref), list(hyp)) / len(ref)
