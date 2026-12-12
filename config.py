"""Central configuration. Every path/threshold can be overridden by environment variable."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _env(name: str, default):
    v = os.environ.get(name)
    if v is None:
        return default
    return type(default)(v)


@dataclass
class BlurConfig:
    # Scores are computed on frames resized to `score_width` so thresholds do not
    # depend on raw resolution. DEFAULTS ARE UNCALIBRATED STARTING POINTS:
    # run utils/calibrate (BlurDetector.calibrate) on your own clear footage.
    score_width: int = _env("LIPSYNC_BLUR_SCORE_WIDTH", 320)
    clear_threshold: float = _env("LIPSYNC_BLUR_CLEAR", 100.0)
    severe_threshold: float = _env("LIPSYNC_BLUR_SEVERE", 30.0)
    severe_frame_ratio_warn: float = 0.30   # warn if >30% frames severely blurred
    mouth_weight: float = 0.7               # weight of mouth-ROI score in combined score


@dataclass
class VideoConfig:
    allowed_extensions: tuple = (".mp4", ".avi", ".mov")
    max_file_mb: int = _env("LIPSYNC_MAX_FILE_MB", 200)
    max_frames: int = _env("LIPSYNC_MAX_FRAMES", 750)      # ~30 s @ 25 fps
    min_frames: int = 8
    target_fps: float = _env("LIPSYNC_TARGET_FPS", 25.0)


@dataclass
class MouthConfig:
    out_size: int = 96            # square mouth crop side (px)
    margin: float = 1.9           # crop side = margin * mouth width
    smooth_alpha: float = 0.6     # EMA weight on previous box (temporal stability)
    max_missing_ratio: float = 0.4


@dataclass
class ModelConfig:
    # Auto-AVSR / "Visual Speech Recognition for Multiple Languages" (mpc001), visual-only.
    # The repo is cloned (not vendored) into third_party/ by scripts/setup_vsr.py.
    name: str = _env("LIPSYNC_MODEL_NAME", "Auto-AVSR VSR (LRS3)")
    repo_dir: str = _env("LIPSYNC_VSR_REPO", str(ROOT / "third_party" / "Visual_Speech_Recognition_for_Multiple_Languages"))
    # LRS3_V_WER19.1 (891 MB, best) or LRS3_V_WER32.3 (186 MB, much lighter on CPU)
    config_name: str = _env("LIPSYNC_VSR_CONFIG", "LRS3_V_WER19.1")
    beam_size: int = _env("LIPSYNC_BEAM", 10)      # paper default is 40; lower = faster on CPU
    device: str = _env("LIPSYNC_DEVICE", "auto")   # auto | cpu | cuda


@dataclass
class AppConfig:
    blur: BlurConfig = field(default_factory=BlurConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    mouth: MouthConfig = field(default_factory=MouthConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data_dir: Path = Path(_env("LIPSYNC_DATA_DIR", str(ROOT / "data")))


CONFIG = AppConfig()
