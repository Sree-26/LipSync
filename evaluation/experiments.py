"""Controlled enhancement experiments. Produces REAL numbers only: needs a recognizer and a
labelled manifest; with neither it raises instead of inventing results.

Manifest CSV columns: video_path, reference, speaker, split   (test split only is evaluated;
speaker leakage between splits is checked and rejected)."""
from __future__ import annotations
import csv, json
from pathlib import Path
from typing import Callable, Dict, List
import cv2, numpy as np
from modules.enhancement import clahe, unsharp, denoise
from evaluation.wer import wer
from evaluation.cer import cer

Frames = List[np.ndarray]


def degrade_blur(frames: Frames, sigma: float = 3.0) -> Frames:
    return [cv2.GaussianBlur(f, (0, 0), sigma) for f in frames]


def sr_cubic(frames: Frames) -> Frames:
    """Baseline 'super-resolution' = 2x bicubic up then back to original size is a no-op; so we
    upscale only. Swap in Real-ESRGAN for the real SR condition."""
    return [cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) for f in frames]


CONDITIONS: Dict[str, Callable[[Frames], Frames]] = {
    "original": lambda fr: fr,
    "blurred": degrade_blur,
    "sharpened": lambda fr: [unsharp(f) for f in fr],
    "denoised": lambda fr: [denoise(f) for f in fr],
    "clahe": lambda fr: [clahe(f) for f in fr],
    "super_resolution": sr_cubic,
}


def load_manifest(path: str) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    spk: Dict[str, set] = {}
    for r in rows:
        spk.setdefault(r["speaker"], set()).add(r["split"])
    leaked = [s for s, sp in spk.items() if len(sp) > 1]
    if leaked:
        raise ValueError(f"Speaker leakage across splits for speakers: {leaked}")
    return [r for r in rows if r["split"] == "test"]


def run_experiments(manifest_path: str, frames_loader: Callable[[str], Frames],
                    recognize: Callable[[Frames], str], conditions=None, out_json: str | None = None) -> dict:
    rows = load_manifest(manifest_path)
    if not rows:
        raise ValueError("No test-split rows in manifest.")
    conditions = conditions or CONDITIONS
    results = {}
    for name, fn in conditions.items():
        w, c = [], []
        for r in rows:
            hyp = recognize(fn(frames_loader(r["video_path"])))
            w.append(wer(r["reference"], hyp)); c.append(cer(r["reference"], hyp))
        results[name] = {"wer": float(np.mean(w)), "cer": float(np.mean(c)), "n": len(rows)}
    if out_json:
        Path(out_json).write_text(json.dumps(results, indent=2))
    return results
