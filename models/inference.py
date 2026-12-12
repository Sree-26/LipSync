from __future__ import annotations
import time
from typing import Sequence
import numpy as np
from modules.recognition import Recognizer, Transcription


def run_inference(recognizer: Recognizer, mouth_clip: Sequence[np.ndarray]) -> Transcription:
    """Runs the real model; any ModelUnavailableError/other exception propagates to the UI."""
    t0 = time.perf_counter()
    out = recognizer.transcribe(mouth_clip)
    out.inference_s = out.inference_s or (time.perf_counter() - t0)
    return out
