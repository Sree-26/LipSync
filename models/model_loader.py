"""Loads a real pretrained VSR model if (and only if) one is installed. Otherwise returns an
UnloadedRecognizer carrying the exact reason, so the UI shows a real status instead of fake output."""
from __future__ import annotations
from pathlib import Path
from config import CONFIG
from modules.recognition import UnloadedRecognizer


def resolve_device(pref: str = CONFIG.model.device) -> str:
    if pref != "auto":
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_recognizer():
    ckpt = Path(CONFIG.model.checkpoint_path)
    try:
        import torch  # noqa: F401
    except Exception as e:  # torch missing or blocked by Windows policy
        return UnloadedRecognizer(f"PyTorch is not importable ({type(e).__name__}). Install torch 2.2.2 (CPU) "
                                  "or run inference in Google Colab.")
    if not ckpt.exists():
        return UnloadedRecognizer(f"Model checkpoint not found at {ckpt}. Set LIPSYNC_CHECKPOINT or download "
                                  "a visual-only checkpoint (see README, model phase).")
    try:
        from models.adapter import build_recognizer   # written in the model-integration phase
    except ImportError:
        return UnloadedRecognizer("Checkpoint present, but the model adapter (models/adapter.py) is not "
                                  "implemented yet.")
    return build_recognizer(ckpt, resolve_device())
