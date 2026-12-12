"""Recognition interface. NEVER returns fabricated text: if no real model is loaded it raises."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence
import numpy as np


class ModelUnavailableError(RuntimeError):
    pass


class RecognitionError(RuntimeError):
    """The model is loaded but this particular clip could not be processed."""


@dataclass
class Transcription:
    text: str
    model_name: str
    confidence: Optional[float]   # only when the model really provides one
    inference_s: float
    note: Optional[str] = None


class Recognizer(Protocol):
    name: str
    def transcribe(self, frames_bgr: Sequence[np.ndarray], fps: float = 25.0) -> Transcription: ...


class UnloadedRecognizer:
    """Placeholder used by the UI until Phase 2 (real checkpoint) is done."""
    name = "none"

    def __init__(self, reason: str):
        self.reason = reason

    def transcribe(self, frames_bgr, fps: float = 25.0):
        raise ModelUnavailableError(self.reason)
