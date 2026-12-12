from __future__ import annotations
import time
from typing import Sequence
import numpy as np
from modules.recognition import Recognizer, Transcription


def run_inference(recognizer: Recognizer, frames_bgr: Sequence[np.ndarray], fps: float = 25.0) -> Transcription:
    """Runs the real model on FULL frames (the model aligns the face/mouth itself).
    ModelUnavailableError / RecognitionError propagate to the UI."""
    t0 = time.perf_counter()
    out = recognizer.transcribe(frames_bgr, fps)
    out.inference_s = out.inference_s or (time.perf_counter() - t0)
    return out
