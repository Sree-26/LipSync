"""End-to-end preprocessing: frames -> mouth boxes -> quality report -> adaptive enhancement -> mouth clip."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from config import CONFIG
from modules.frame_extraction import extract_frames
from modules.blur_detection import BlurDetector, QualityReport
from modules.enhancement import plan_enhancement, apply_plan, EnhancementPlan
from modules.mouth_extraction import extract_mouths, fill_gaps, MouthResult


@dataclass
class PipelineResult:
    meta: dict
    original_frames: List[np.ndarray]
    enhanced_frames: List[np.ndarray]
    mouth_original: List[np.ndarray]
    mouth_enhanced: List[np.ndarray]
    quality: QualityReport
    plan: EnhancementPlan
    mouth: MouthResult
    warnings: List[str]


def run_preprocessing(path: str, detector: Optional[BlurDetector] = None, use_sr: bool = False,
                      progress=lambda p, msg: None) -> PipelineResult:
    detector = detector or BlurDetector()
    progress(0.05, "Reading video")
    frames, meta, notes = extract_frames(path)
    progress(0.25, "Detecting face and mouth")
    mouth = extract_mouths(frames)
    progress(0.5, "Analysing blur")
    quality = detector.analyze(frames, mouth.boxes)
    low_res = min(meta["width"], meta["height"]) < 240
    plan = plan_enhancement(quality.overall, frames[len(frames) // 2], low_res, use_sr)
    progress(0.7, "Enhancing" if plan.applied else "No enhancement needed")
    enhanced = apply_plan(frames, plan) if plan.applied else frames
    # Re-extract mouth from enhanced frames only if enhancement changed geometry-neutral pixels
    mouth_enh = extract_mouths(enhanced) if plan.applied else mouth
    mo = fill_gaps(mouth.crops)
    me = fill_gaps(mouth_enh.crops)
    progress(1.0, "Done")
    warns = notes + quality.warnings + mouth.warnings + [plan.reason]
    return PipelineResult(meta, frames, enhanced, mo, me, quality, plan, mouth, warns)
