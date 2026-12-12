"""Adapter for the pretrained Auto-AVSR visual-only model (github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages).

Why an adapter instead of their InferencePipeline: their data loader imports torchaudio at module
level, which is blocked on your Windows machine. We only need (a) their model + beam search and
(b) their mouth-alignment recipe, so we import just those and reproduce the video transform with
numpy. Preprocessing deliberately mirrors the original so the pretrained weights see the input
distribution they were trained on:
    25 fps -> MediaPipe face keypoints -> similarity-align to mean face -> 96x96 mouth patch
    -> grayscale -> /255 -> centre-crop 88x88 -> normalise (mean 0.421, std 0.165)

Licence: that repo ships a research / private-study licence (BBC LRS2 terms). It is cloned, not
copied into this project, and the model must not be used commercially.
"""
from __future__ import annotations
import sys, time
from configparser import ConfigParser
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from config import CONFIG
from modules.recognition import ModelUnavailableError, RecognitionError, Transcription

MODEL_FPS = 25.0
MIN_FRAMES = 12


# ----------------------------------------------------------------------------- preprocessing
def resample_to_model_fps(frames: Sequence[np.ndarray], fps: float) -> List[np.ndarray]:
    """The model was trained at 25 fps; pick frames by index so speech timing matches."""
    if fps <= 0 or abs(fps - MODEL_FPS) < 0.5:
        return list(frames)
    n_out = max(1, int(len(frames) * MODEL_FPS / fps))
    idx = np.linspace(0, len(frames) - 1, n_out).astype(int)
    return [frames[i] for i in idx]


def normalise_patches(gray96: np.ndarray) -> np.ndarray:
    """(T,96,96) uint8 -> (1,T,88,88) float32, exactly the original VideoTransform."""
    x = gray96.astype(np.float32) / 255.0
    x = x[:, 4:92, 4:92]                      # CenterCrop(88) from 96
    x = (x - 0.421) / 0.165
    return x[None]


def _face_keypoints(frames_rgb: Sequence[np.ndarray], model_selection: int):
    import mediapipe as mp
    det = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5, model_selection=model_selection)
    kp_ids = [mp.solutions.face_detection.FaceKeyPoint(i).value for i in range(4)]  # R-eye, L-eye, nose, mouth
    out = []
    try:
        for f in frames_rgb:
            h, w = f.shape[:2]
            res = det.process(f)
            if not res.detections:
                out.append(None); continue
            best = max(res.detections, key=lambda d: d.location_data.relative_bounding_box.width *
                                                      d.location_data.relative_bounding_box.height)
            kps = best.location_data.relative_keypoints
            out.append(np.array([[int(kps[i].x * w), int(kps[i].y * h)] for i in kp_ids]))
    finally:
        det.close()
    return out


def detect_keypoints(frames_bgr: Sequence[np.ndarray]):
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
    kps = _face_keypoints(rgb, model_selection=1)           # full-range detector first
    if all(k is None for k in kps):
        kps = _face_keypoints(rgb, model_selection=0)       # then short-range, as the original does
    return rgb, kps


def build_video_process(repo_dir: Path):
    sys.path.append(str(repo_dir))
    from pipelines.detectors.mediapipe.video_process import VideoProcess  # needs scikit-image only
    return VideoProcess(convert_gray=True)


def frames_to_model_input(frames_bgr: Sequence[np.ndarray], fps: float, video_process) -> np.ndarray:
    frames = resample_to_model_fps(frames_bgr, fps)
    if len(frames) < MIN_FRAMES:
        raise RecognitionError(f"Clip too short ({len(frames)} frames at 25 fps); need at least {MIN_FRAMES} "
                               "(about half a second).")
    rgb, kps = detect_keypoints(frames)
    found = sum(k is not None for k in kps)
    if found / len(kps) < 0.6:
        raise RecognitionError(f"Face found in only {found}/{len(kps)} frames; cannot align the mouth reliably.")
    try:
        patches = video_process(np.asarray(rgb), kps)
    except Exception as e:                                   # their cut_patch raises on extreme head offsets
        raise RecognitionError(f"Mouth alignment failed ({e}). Keep your face centred and facing the camera.")
    if patches is None or len(patches) == 0:
        raise RecognitionError("No mouth region could be extracted.")
    return normalise_patches(patches)


# ----------------------------------------------------------------------------- recogniser
class VSRRecognizer:
    def __init__(self, avsr, video_process, name: str, note: Optional[str] = None):
        self.avsr, self.video_process, self.name, self.note = avsr, video_process, name, note

    @staticmethod
    def _to_tensor(arr: np.ndarray):
        import torch
        return torch.from_numpy(arr)

    def transcribe(self, frames_bgr: Sequence[np.ndarray], fps: float = 25.0) -> Transcription:
        t0 = time.perf_counter()
        data = frames_to_model_input(frames_bgr, fps, self.video_process)
        text = self.avsr.infer(self._to_tensor(data))
        # The model gives no calibrated confidence, so none is reported.
        return Transcription(text=text.strip(), model_name=self.name, confidence=None,
                             inference_s=time.perf_counter() - t0, note=self.note)


def _resolve(repo: Path, rel: str) -> Optional[Path]:
    return (repo / rel) if rel else None


def build_recognizer(device: str) -> VSRRecognizer:
    cfg = CONFIG.model
    repo = Path(cfg.repo_dir)
    ini = repo / "configs" / f"{cfg.config_name}.ini"
    if not ini.is_file():
        raise ModelUnavailableError(f"Config {ini} not found. Run: python scripts/setup_vsr.py")
    c = ConfigParser(); c.read(ini)
    model_pth = _resolve(repo, c.get("model", "model_path"))
    model_json = _resolve(repo, c.get("model", "model_conf"))
    missing = [str(p) for p in (model_pth, model_json) if not p.is_file()]
    if missing:
        raise ModelUnavailableError("Model weights missing: " + ", ".join(missing) +
                                    ". Download them as described in README (model setup).")
    lm_pth, lm_json = _resolve(repo, c.get("model", "rnnlm")), _resolve(repo, c.get("model", "rnnlm_conf"))
    lm_ok = lm_pth.is_file() and lm_json.is_file()
    note = None if lm_ok else "Language model not found: decoding without it, so accuracy will be lower."

    sys.path.append(str(repo))
    try:
        from pipelines.model import AVSR
    except Exception as e:
        raise ModelUnavailableError(f"Could not import the VSR model code ({type(e).__name__}: {e}). "
                                    "On Python 3.12+ the old 'distutils' module is gone; use Python 3.11.")
    avsr = AVSR("video", str(model_pth), str(model_json),
                str(lm_pth) if lm_ok else None, str(lm_json) if lm_ok else None,
                penalty=c.getfloat("decode", "penalty"), ctc_weight=c.getfloat("decode", "ctc_weight"),
                lm_weight=c.getfloat("decode", "lm_weight") if lm_ok else 0.0,
                beam_size=cfg.beam_size, device=device)
    return VSRRecognizer(avsr, build_video_process(repo), f"{cfg.name} [{cfg.config_name}]", note)
