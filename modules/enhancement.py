"""Adaptive enhancement. Strategy depends on measured quality; severe blur is NOT enhanced."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Sequence
import cv2, numpy as np
from modules.blur_detection import CLEAR, MODERATE, SEVERE


def clahe(frame: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def unsharp(frame: np.ndarray, sigma: float = 1.5, amount: float = 0.8) -> np.ndarray:
    """Controlled sharpening (amount capped to limit halos)."""
    amount = float(np.clip(amount, 0.0, 1.5))
    blur = cv2.GaussianBlur(frame, (0, 0), sigma)
    return cv2.addWeighted(frame, 1 + amount, blur, -amount, 0)


def denoise(frame: np.ndarray, strength: float = 5.0) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(frame, None, strength, strength, 5, 15)


def estimate_noise(frame: np.ndarray) -> float:
    """Immerkaer fast noise sigma estimate."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = g.shape
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    s = np.abs(cv2.filter2D(g, -1, k)[1:-1, 1:-1]).sum()
    return float(s * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def contrast_std(frame: np.ndarray) -> float:
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).std())


def super_resolution_available() -> bool:
    try:
        import realesrgan  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class EnhancementPlan:
    steps: List[str]
    reason: str
    applied: bool


def plan_enhancement(category: str, sample: np.ndarray, low_res: bool = False,
                     use_sr: bool = False) -> EnhancementPlan:
    if category == SEVERE:
        return EnhancementPlan([], "Severe blur: original detail unrecoverable; frames left untouched "
                                   "(no fabricated detail). Recommend recording a clearer video.", False)
    if category == CLEAR and not low_res:
        return EnhancementPlan([], "Clear video: original frames used.", False)
    steps: List[str] = []
    if estimate_noise(sample) > 4.0:
        steps.append("denoise")
    if contrast_std(sample) < 45:
        steps.append("clahe")
    if category == MODERATE:
        steps.append("unsharp")
    if low_res and use_sr:
        steps.append("super_resolution" if super_resolution_available() else "upscale_cubic")
    return EnhancementPlan(steps, f"{category.capitalize()} quality: controlled enhancement.", bool(steps))


def apply_plan(frames: Sequence[np.ndarray], plan: EnhancementPlan) -> List[np.ndarray]:
    out = []
    for f in frames:
        g = f
        for s in plan.steps:
            if s == "denoise":
                g = denoise(g)
            elif s == "clahe":
                g = clahe(g)
            elif s == "unsharp":
                g = unsharp(g)
            elif s == "upscale_cubic":
                g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            elif s == "super_resolution":
                raise NotImplementedError("Real-ESRGAN hook not wired yet; use upscale_cubic.")
        out.append(g)
    return out
