"""Wrapper around the vendored Auto-AVSR lip-reading pipeline (CPU)."""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import ENGINE_DIR

CONFIG = "configs/LRS3_V_WER19.1.ini"
WEIGHT_FILES = [
    "benchmarks/LRS3/models/LRS3_V_WER19.1/model.json",
    "benchmarks/LRS3/models/LRS3_V_WER19.1/model.pth",
    "benchmarks/LRS3/language_models/lm_en_subword/model.json",
    "benchmarks/LRS3/language_models/lm_en_subword/model.pth",
]


class EngineSetupError(RuntimeError):
    pass


@dataclass
class Reading:
    raw: str          # what the model printed (ALL CAPS)
    seconds: float    # time the model took


def missing_files(engine_dir: Path = ENGINE_DIR) -> list[str]:
    return [f for f in [CONFIG, *WEIGHT_FILES] if not (Path(engine_dir) / f).is_file()]


class VSREngine:
    def __init__(self, engine_dir: Path = ENGINE_DIR, detector: str = "mediapipe", threads: int | None = None):
        self.engine_dir = Path(engine_dir).resolve()
        missing = missing_files(self.engine_dir)
        if missing:
            raise EngineSetupError(
                "Missing model files:\n  " + "\n  ".join(missing) + "\nRun:  python scripts/download_weights.py")
        import torch
        self._torch = torch
        n = threads or max(1, (os.cpu_count() or 4) - 1)   # leave a core free so the camera window stays smooth
        torch.set_num_threads(n)
        self.threads = n
        if str(self.engine_dir) not in sys.path:
            sys.path.insert(0, str(self.engine_dir))
        self._lock = threading.Lock()
        t0 = time.time()
        cwd = os.getcwd()
        os.chdir(self.engine_dir)            # the engine's config uses paths relative to its own folder
        try:
            from pipelines.pipeline import InferencePipeline
            self.pipe = InferencePipeline(CONFIG, device=torch.device("cpu"), detector=detector, face_track=True)
        except AttributeError as e:
            if "solutions" in str(e):
                raise EngineSetupError(
                    "Your MediaPipe is too new (it dropped the 'solutions' API). Reinstall the pinned one:\n"
                    "  pip install mediapipe==0.10.21 \"numpy<2\"") from e
            raise
        finally:
            os.chdir(cwd)
        self.load_seconds = time.time() - t0

    def read(self, video_path: str | Path) -> Reading:
        path = str(Path(video_path).resolve())
        with self._lock, self._torch.no_grad():
            t0 = time.time()
            raw = self.pipe(path)
            return Reading(raw=str(raw).strip(), seconds=time.time() - t0)
