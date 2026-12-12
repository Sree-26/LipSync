import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, cv2, pytest
from config import CONFIG
from models import adapter
from modules.recognition import ModelUnavailableError, RecognitionError, UnloadedRecognizer

REPO = pathlib.Path(CONFIG.model.repo_dir)
needs_repo = pytest.mark.skipif(not (REPO / "pipelines").is_dir(), reason="run scripts/setup_vsr.py first")


def test_resample_to_25fps():
    frames = list(range(60))
    assert len(adapter.resample_to_model_fps(frames, 30.0)) == 50
    assert len(adapter.resample_to_model_fps(frames, 25.0)) == 60
    assert len(adapter.resample_to_model_fps(frames, 24.9)) == 60   # within tolerance, untouched


def test_normalise_matches_original_transform():
    g = np.full((5, 96, 96), 255, np.uint8)
    out = adapter.normalise_patches(g)
    assert out.shape == (1, 5, 88, 88) and out.dtype == np.float32
    assert out[0, 0, 0, 0] == pytest.approx((1 - 0.421) / 0.165, rel=1e-5)


@needs_repo
def test_real_portrait_goes_through_detection_and_alignment():
    """skimage's bundled astronaut portrait is a real face: exercises MediaPipe face detection,
    the original mean-face alignment, and our normalisation end to end (no model weights needed)."""
    from skimage import data
    face_bgr = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    frames = [face_bgr.copy() for _ in range(30)]
    vp = adapter.build_video_process(REPO)
    x = adapter.frames_to_model_input(frames, 25.0, vp)
    assert x.shape == (1, 30, 88, 88) and np.isfinite(x).all()
    # the crop must contain real image content, not a blank border
    assert x.std() > 0.1


@needs_repo
def test_no_face_raises_recognition_error():
    vp = adapter.build_video_process(REPO)
    frames = [np.random.default_rng(i).integers(0, 255, (240, 320, 3), dtype=np.uint8) for i in range(30)]
    with pytest.raises(RecognitionError, match="Face found"):
        adapter.frames_to_model_input(frames, 25.0, vp)


@needs_repo
def test_too_short_clip():
    vp = adapter.build_video_process(REPO)
    with pytest.raises(RecognitionError, match="too short"):
        adapter.frames_to_model_input([np.zeros((100, 100, 3), np.uint8)] * 5, 25.0, vp)


def test_recognizer_plumbing_with_fake_model(monkeypatch):
    """Only checks wiring: frames -> model input -> text/timing. The 'model' here is a test double,
    clearly not part of the app (the app never fakes output)."""
    seen = {}
    class Fake:
        def infer(self, x): seen["shape"] = x.shape; return " hello world "
    monkeypatch.setattr(adapter, "frames_to_model_input", lambda f, fps, vp: np.zeros((1, 20, 88, 88), np.float32))
    monkeypatch.setattr(adapter.VSRRecognizer, "_to_tensor", staticmethod(lambda a: a))
    r = adapter.VSRRecognizer(Fake(), None, "test-model")
    t = r.transcribe([np.zeros((10, 10, 3), np.uint8)] * 20, 25.0)
    assert t.text == "hello world" and t.confidence is None and seen["shape"] == (1, 20, 88, 88)


def test_loader_reports_reason_when_not_ready(monkeypatch, tmp_path):
    from models import model_loader
    monkeypatch.setattr(CONFIG.model, "repo_dir", str(tmp_path / "nope"))
    try:
        import torch  # noqa
        expected = "Model code not found"
    except Exception:
        expected = "PyTorch is not importable"
    r = model_loader.load_recognizer()
    assert isinstance(r, UnloadedRecognizer) and expected in r.reason
    with pytest.raises(ModelUnavailableError):
        r.transcribe([], 25.0)
