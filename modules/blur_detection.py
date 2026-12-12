"""Laplacian-variance blur detection (full frame + mouth ROI) with configurable,
calibratable thresholds."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import cv2, numpy as np
from config import CONFIG, BlurConfig

CLEAR, MODERATE, SEVERE = "clear", "moderate", "severe"


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _norm_gray(img: np.ndarray, width: int) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = g.shape[:2]
    if w != width:
        g = cv2.resize(g, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    return g


@dataclass
class QualityReport:
    scores: List[float]
    categories: List[str]
    overall: str
    severe_ratio: float
    stats: dict
    warnings: List[str] = field(default_factory=list)
    calibrated: bool = False


class BlurDetector:
    def __init__(self, cfg: BlurConfig = CONFIG.blur):
        self.cfg = cfg
        self.calibrated = False

    # ---- scoring -------------------------------------------------------
    def frame_score(self, frame: np.ndarray, mouth_box: Optional[Tuple[int, int, int, int]] = None) -> float:
        """Combined sharpness. mouth_box=(x0,y0,x1,y1) in frame pixels. The mouth ROI is
        scored at its own native-ish scale (resized to 96 px) so a sharp face with a
        blurry mouth is still penalised."""
        face = laplacian_variance(_norm_gray(frame, self.cfg.score_width))
        if mouth_box is None:
            return face
        x0, y0, x1, y1 = [int(v) for v in mouth_box]
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return face
        mouth = laplacian_variance(_norm_gray(frame[y0:y1, x0:x1], 96))
        a = self.cfg.mouth_weight
        return a * mouth + (1 - a) * face

    def classify(self, score: float) -> str:
        if score < self.cfg.severe_threshold:
            return SEVERE
        if score < self.cfg.clear_threshold:
            return MODERATE
        return CLEAR

    # ---- calibration ---------------------------------------------------
    def calibrate(self, clear_scores: Sequence[float], severe_fraction: float = 0.15,
                  clear_fraction: float = 0.5) -> None:
        """Derive thresholds from scores of known-sharp footage of YOUR camera/dataset:
        clear >= clear_fraction*median, severe < severe_fraction*median."""
        med = float(np.median(clear_scores))
        if med <= 0:
            raise ValueError("Calibration scores have zero median; footage is blank or invalid.")
        self.cfg.clear_threshold = clear_fraction * med
        self.cfg.severe_threshold = severe_fraction * med
        self.calibrated = True

    # ---- video-level ---------------------------------------------------
    def analyze(self, frames: Sequence[np.ndarray],
                mouth_boxes: Optional[Sequence[Optional[Tuple[int, int, int, int]]]] = None) -> QualityReport:
        scores = [self.frame_score(f, mouth_boxes[i] if mouth_boxes else None) for i, f in enumerate(frames)]
        cats = [self.classify(s) for s in scores]
        n = len(cats)
        sev = cats.count(SEVERE) / n
        mod = cats.count(MODERATE) / n
        if sev > self.cfg.severe_frame_ratio_warn:
            overall = SEVERE
        elif (mod + sev) > 0.5:
            overall = MODERATE
        else:
            overall = CLEAR
        arr = np.asarray(scores)
        stats = {"mean": float(arr.mean()), "median": float(np.median(arr)), "min": float(arr.min()),
                 "max": float(arr.max()), "std": float(arr.std()),
                 "clear_pct": 100 * cats.count(CLEAR) / n, "moderate_pct": 100 * mod, "severe_pct": 100 * sev}
        warns: List[str] = []
        if not self.calibrated:
            warns.append("Blur thresholds are uncalibrated defaults; results are indicative only.")
        if overall == SEVERE:
            warns.append("Video quality is insufficient: many frames are severely blurred. Lost mouth detail "
                         "cannot be recovered, so enhancement is disabled. Please record a clearer video.")
        return QualityReport(scores, cats, overall, sev, stats, warns, self.calibrated)
