from __future__ import annotations
from pathlib import Path
import cv2
from config import CONFIG


class VideoValidationError(Exception):
    """Raised with a user-readable message when a video cannot be used."""


def validate_video_file(path: str | Path, cfg=CONFIG.video) -> dict:
    p = Path(path)
    if not p.exists():
        raise VideoValidationError(f"File not found: {p.name}")
    if p.suffix.lower() not in cfg.allowed_extensions:
        raise VideoValidationError(
            f"Unsupported format '{p.suffix}'. Allowed: {', '.join(cfg.allowed_extensions)}")
    size_mb = p.stat().st_size / 1e6
    if size_mb == 0:
        raise VideoValidationError("File is empty.")
    if size_mb > cfg.max_file_mb:
        raise VideoValidationError(f"File is {size_mb:.0f} MB; limit is {cfg.max_file_mb} MB.")
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise VideoValidationError("Video could not be opened (corrupted or unsupported codec).")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoValidationError("Video opened but no frames could be decoded (corrupted file).")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        h, w = frame.shape[:2]
    finally:
        cap.release()
    if fps <= 0 or fps > 240:
        fps = cfg.target_fps  # container lied; fall back, caller is told via metadata
        fps_assumed = True
    else:
        fps_assumed = False
    return {"path": str(p), "width": w, "height": h, "fps": float(fps), "fps_assumed": fps_assumed,
            "frame_count": n, "duration_s": (n / fps) if n and fps else None, "size_mb": size_mb}
