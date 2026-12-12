"""Loads the real pretrained model if everything is in place; otherwise returns an
UnloadedRecognizer with the exact reason (shown in the UI). Never fabricates output."""
from __future__ import annotations
from pathlib import Path
from config import CONFIG
from modules.recognition import UnloadedRecognizer, ModelUnavailableError


def resolve_device(pref: str = None) -> str:
    pref = pref or CONFIG.model.device
    if pref != "auto":
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_recognizer():
    try:
        import torch  # noqa: F401
    except Exception as e:
        return UnloadedRecognizer(f"PyTorch is not importable ({type(e).__name__}). Install torch 2.2.2 (CPU) "
                                  "locally (pip install -r requirements-model.txt). The hosted demo does not include the model.")
    repo = Path(CONFIG.model.repo_dir)
    if not repo.is_dir():
        return UnloadedRecognizer(f"Model code not found at {repo}. Run: python scripts/setup_vsr.py")
    try:
        from models.adapter import build_recognizer
        return build_recognizer(resolve_device())
    except ModelUnavailableError as e:
        return UnloadedRecognizer(str(e))
    except Exception as e:
        return UnloadedRecognizer(f"Model failed to load: {type(e).__name__}: {e}")
