"""Turning webcam frames or uploaded videos into the short grayscale clips the engine expects."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class ClipSettings:
    fps: int = 25                 # the pretrained model was trained on 25 fps video
    width: int = 320
    height: int = 240
    jpeg_quality: Optional[int] = None   # e.g. 25 mimics Chaplin's heavy compression; None = off
    min_seconds: float = 1.0      # shorter takes are thrown away
    max_seconds: float = 20.0     # recording stops by itself after this


@dataclass
class Clip:
    path: Path
    frames: int
    seconds: float


def prepare_frame(frame_bgr: np.ndarray, s: ClipSettings) -> np.ndarray:
    """Resize, convert to grayscale and (optionally) JPEG-round-trip one frame."""
    if frame_bgr.shape[1] != s.width or frame_bgr.shape[0] != s.height:
        frame_bgr = cv2.resize(frame_bgr, (s.width, s.height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    if s.jpeg_quality:
        ok, buf = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), int(s.jpeg_quality)])
        if ok:
            gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return gray


def _open_writer(path: Path, s: ClipSettings) -> cv2.VideoWriter:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), s.fps, (s.width, s.height), False)
    if not w.isOpened():
        raise RuntimeError("OpenCV could not open a video writer (mp4v). Check your opencv-python install.")
    return w


class ClipRecorder:
    """Push-to-talk recorder. Feed it every camera frame; toggle() starts and stops a take."""

    def __init__(self, settings: ClipSettings, out_dir: Path):
        self.s = settings
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._writer: Optional[cv2.VideoWriter] = None
        self._path: Optional[Path] = None
        self._frames = 0
        self._next_t: Optional[float] = None
        self._counter = 0

    @property
    def recording(self) -> bool:
        return self._writer is not None

    @property
    def seconds(self) -> float:
        return self._frames / self.s.fps

    def toggle(self) -> Optional[Clip]:
        """Start a take, or stop it and return the clip (None if it was too short)."""
        if self.recording:
            return self._finish()
        self._counter += 1
        self._path = self.out_dir / f"take_{int(time.time() * 1000)}_{self._counter}.mp4"
        self._writer = _open_writer(self._path, self.s)
        self._frames, self._next_t = 0, None
        return None

    def push(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> Optional[Clip]:
        """Offer a camera frame. Returns a Clip only when the take auto-stops at max_seconds.

        Frames are scheduled on a fixed 1/fps grid: a faster camera is thinned without drift,
        a slower one has frames repeated (a few at most) so the clip keeps a true time base.
        """
        if not self.recording:
            return None
        now = time.monotonic() if now is None else now
        dt = 1.0 / self.s.fps
        if self._next_t is None:
            writes, self._next_t = 1, now + dt
        else:
            writes, tol = 0, 0.5 * dt
            while now + tol >= self._next_t and writes < 3:
                writes += 1
                self._next_t += dt
            if writes == 0:
                return None
            if now + tol >= self._next_t:          # stalled for a long time: do not burst-write
                self._next_t = now + dt
        gray = prepare_frame(frame_bgr, self.s)
        for _ in range(writes):
            self._writer.write(gray)
        self._frames += writes
        if self.seconds >= self.s.max_seconds:
            return self._finish()
        return None

    def _finish(self) -> Optional[Clip]:
        self._writer.release()
        clip = Clip(self._path, self._frames, self.seconds)
        self._writer, self._path = None, None
        if clip.seconds < self.s.min_seconds:
            clip.path.unlink(missing_ok=True)
            return None
        return clip

    def discard(self) -> None:
        if self.recording:
            self._writer.release()
            self._path.unlink(missing_ok=True)
            self._writer, self._path = None, None


def normalize_video(src: str | Path, dst: str | Path, s: ClipSettings) -> Clip:
    """Re-encode any uploaded/recorded video to the engine format: s.fps, grayscale, capped length."""
    cap = cv2.VideoCapture(str(src))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not (5 <= (src_fps or 0) <= 120):
        src_fps = float(s.fps)
    limit = int(src_fps * s.max_seconds)
    frames = []
    while len(frames) < limit:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise ValueError("Could not read any frames from this video.")
    n_out = max(1, int(round(len(frames) / src_fps * s.fps)))
    idx = np.linspace(0, len(frames) - 1, n_out).round().astype(int)
    dst = Path(dst)
    w = _open_writer(dst, s)
    for i in idx:
        w.write(prepare_frame(frames[i], s))
    w.release()
    return Clip(dst, n_out, n_out / s.fps)
