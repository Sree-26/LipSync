from __future__ import annotations
from typing import Sequence


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate = (S+D+I)/N. Can exceed 1.0 when hypothesis has many insertions."""
    ref = _norm(reference).split()
    hyp = _norm(hypothesis).split()
    if not ref:
        raise ValueError("Reference is empty; WER undefined.")
    return edit_distance(ref, hyp) / len(ref)
