"""Video + webcam input. Never touches audio."""
from __future__ import annotations
import cv2
from utils.validators import validate_video_file, VideoValidationError

__all__ = ["validate_video_file", "VideoValidationError", "webcam_available", "WebcamCapture"]


def webcam_available(index: int = 0) -> bool:
    cap = cv2.VideoCapture(index)
    try:
        ok = cap.isOpened() and cap.read()[0]
    finally:
        cap.release()
    return bool(ok)


class WebcamCapture:
    """Context-managed webcam with explicit error when unavailable."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.index, self.width, self.height = index, width, height
        self.cap = None

    def __enter__(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Webcam unavailable. Check permissions and that no other app is using it.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return self

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def __exit__(self, *exc):
        if self.cap is not None:
            self.cap.release()
