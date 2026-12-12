from __future__ import annotations
from typing import List
import cv2, numpy as np
from config import CONFIG
from utils.validators import validate_video_file, VideoValidationError


def extract_frames(path: str, max_frames: int | None = None, cfg=CONFIG.video):
    """Return (frames_bgr list in temporal order, metadata dict, notes list).
    Long videos are truncated to max_frames (a note is returned, never silent)."""
    meta = validate_video_file(path, cfg)
    max_frames = max_frames or cfg.max_frames
    notes: List[str] = []
    if meta["fps_assumed"]:
        notes.append(f"Container reported no valid FPS; assumed {cfg.target_fps:g}.")
    cap = cv2.VideoCapture(path)
    frames: List[np.ndarray] = []
    try:
        while len(frames) < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        truncated = cap.read()[0]
    finally:
        cap.release()
    if truncated:
        notes.append(f"Video truncated to first {max_frames} frames "
                     f"(~{max_frames / meta['fps']:.1f}s) to keep processing bounded.")
    if len(frames) < cfg.min_frames:
        raise VideoValidationError(f"Only {len(frames)} frames decoded; need at least {cfg.min_frames}.")
    meta["frames_read"] = len(frames)
    return frames, meta, notes
