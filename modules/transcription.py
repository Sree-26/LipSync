from __future__ import annotations
from modules.recognition import Transcription

LIMITATIONS = ("Lip reading from video alone is inherently ambiguous (many sounds look alike) and is far less "
               "accurate than audio speech recognition. Treat output as a best guess.")


def describe(t: Transcription) -> tuple[str, str]:
    """-> (status, message). status in ok | empty | uncertain."""
    text = (t.text or "").strip()
    if not text:
        return "empty", "The model returned no text. The clip may be too short, too blurry, or have no mouth movement."
    if t.confidence is not None and t.confidence < 0.4:
        return "uncertain", f"Low model confidence ({t.confidence:.0%}). Treat this transcription with caution."
    return "ok", "Transcription complete."


def as_txt(t: Transcription) -> str:
    return f"{t.text}\n\n--\nModel: {t.model_name}\nInference: {t.inference_s:.2f}s\nNote: {LIMITATIONS}\n"
