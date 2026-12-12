"""Aligned, temporally-smoothed mouth crops from FaceMesh landmarks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import cv2, numpy as np
from config import CONFIG, MouthConfig
from modules.face_detection import FaceDetector

LEFT_CORNER, RIGHT_CORNER = 61, 291
LIP_IDX = sorted({i for pair in __import__("mediapipe").solutions.face_mesh.FACEMESH_LIPS for i in pair})


@dataclass
class MouthResult:
    crops: List[Optional[np.ndarray]]                     # grayscale-able BGR crops; None where missing
    boxes: List[Optional[Tuple[int, int, int, int]]]      # axis-aligned bbox in source frame
    face_status: List[str]
    missing_ratio: float
    warnings: List[str]


def extract_mouths(frames: Sequence[np.ndarray], cfg: MouthConfig = CONFIG.mouth,
                   detector: Optional[FaceDetector] = None) -> MouthResult:
    det = detector or FaceDetector()
    own = detector is None
    crops, boxes, status = [], [], []
    state = None      # (cx, cy, side, angle) smoothed
    last_crop = None
    try:
        for f in frames:
            r = det.detect(f)
            status.append(r.status)
            if r.landmarks is None:
                crops.append(None); boxes.append(None)
                continue
            lm = r.landmarks
            lips = lm[LIP_IDX]
            c = lips.mean(0)
            l, rr = lm[LEFT_CORNER], lm[RIGHT_CORNER]
            width = float(np.linalg.norm(rr - l))
            angle = float(np.degrees(np.arctan2(rr[1] - l[1], rr[0] - l[0])))
            cur = np.array([c[0], c[1], width * cfg.margin, angle], np.float64)
            state = cur if state is None else cfg.smooth_alpha * state + (1 - cfg.smooth_alpha) * cur
            cx, cy, side, ang = state
            side = max(side, 16.0)
            M = cv2.getRotationMatrix2D((cx, cy), ang, cfg.out_size / side)
            M[0, 2] += cfg.out_size / 2 - cx
            M[1, 2] += cfg.out_size / 2 - cy
            crop = cv2.warpAffine(f, M, (cfg.out_size, cfg.out_size), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            crops.append(crop)
            boxes.append((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
    finally:
        if own:
            det.close()
    missing = sum(c is None for c in crops) / max(1, len(crops))
    warns = []
    if missing > cfg.max_missing_ratio:
        warns.append(f"Face/mouth missing in {missing:.0%} of frames; recognition would be unreliable.")
    elif missing > 0:
        warns.append(f"Face missing in {missing:.0%} of frames; gaps filled by holding the last valid crop.")
    if "multiple_faces" in status:
        warns.append("Multiple faces detected; the largest face is tracked as the speaker.")
    return MouthResult(crops, boxes, status, missing, warns)


def fill_gaps(crops: Sequence[Optional[np.ndarray]]) -> List[np.ndarray]:
    """Hold last valid crop (back-fill leading gaps). Raises if no valid crop exists."""
    valid = [c for c in crops if c is not None]
    if not valid:
        raise ValueError("No mouth region detected in any frame.")
    out, last = [], valid[0]
    for c in crops:
        last = c if c is not None else last
        out.append(last)
    return out
