import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pytest
from evaluation.wer import wer
from evaluation.cer import cer
from modules.blur_detection import BlurDetector, CLEAR, MODERATE, SEVERE
from modules.enhancement import plan_enhancement, apply_plan, clahe, unsharp
from modules.recognition import UnloadedRecognizer, ModelUnavailableError
from modules.frame_extraction import extract_frames
from utils.validators import VideoValidationError, validate_video_file
from modules.face_detection import FaceDetector
from modules.mouth_extraction import extract_mouths, fill_gaps
from evaluation.experiments import load_manifest


def textured(seed=0, size=(240, 320)):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
    return img


def write_video(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


# ---- metrics
def test_wer_cer_known_values():
    assert wer("the cat sat", "the cat sat") == 0
    assert wer("the cat sat", "the dog sat") == pytest.approx(1 / 3)
    assert wer("a b", "a b c d") == 1.0            # insertions
    assert cer("abc", "abd") == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        wer("", "x")


# ---- blur
def test_blur_score_ordering_and_categories():
    d = BlurDetector()
    sharp = textured()
    mod = cv2.GaussianBlur(sharp, (0, 0), 1.2)
    sev = cv2.GaussianBlur(sharp, (0, 0), 6)
    s0, s1, s2 = d.frame_score(sharp), d.frame_score(mod), d.frame_score(sev)
    assert s0 > s1 > s2
    assert d.classify(s0) == CLEAR and d.classify(s2) == SEVERE


def test_mouth_roi_penalises_blurry_mouth():
    d = BlurDetector()
    img = textured()
    img[100:160, 120:200] = cv2.GaussianBlur(img[100:160, 120:200], (0, 0), 6)
    assert d.frame_score(img, (120, 100, 200, 160)) < d.frame_score(img)


def test_calibration_changes_thresholds():
    d = BlurDetector()
    d.calibrate([200, 220, 210])
    assert d.cfg.clear_threshold == pytest.approx(105) and d.calibrated


def test_video_level_severe_warning():
    d = BlurDetector()
    frames = [cv2.GaussianBlur(textured(i), (0, 0), 8) for i in range(10)]
    r = d.analyze(frames)
    assert r.overall == SEVERE and any("insufficient" in w for w in r.warnings)


# ---- enhancement
def test_severe_not_enhanced():
    p = plan_enhancement(SEVERE, textured())
    assert not p.applied and p.steps == []


def test_clear_untouched_moderate_enhanced():
    flat = np.full((240, 320, 3), 128, np.uint8)
    assert not plan_enhancement(CLEAR, textured()).applied
    p = plan_enhancement(MODERATE, flat)
    assert "unsharp" in p.steps and "clahe" in p.steps
    out = apply_plan([flat], p)[0]
    assert out.shape == flat.shape


def test_enhancement_increases_sharpness():
    d = BlurDetector()
    blurred = cv2.GaussianBlur(textured(), (0, 0), 1.5)
    assert d.frame_score(unsharp(blurred)) > d.frame_score(blurred)


# ---- validation / input
def test_unsupported_and_corrupt(tmp_path):
    bad = tmp_path / "x.mkv"; bad.write_bytes(b"123")
    with pytest.raises(VideoValidationError, match="Unsupported"):
        validate_video_file(bad)
    corrupt = tmp_path / "c.mp4"; corrupt.write_bytes(b"not a video at all" * 100)
    with pytest.raises(VideoValidationError):
        validate_video_file(corrupt)
    with pytest.raises(VideoValidationError, match="not found"):
        validate_video_file(tmp_path / "nope.mp4")


def test_extract_frames_and_truncation(tmp_path):
    p = tmp_path / "v.mp4"
    write_video(p, [textured(i) for i in range(40)])
    frames, meta, notes = extract_frames(str(p), max_frames=20)
    assert len(frames) == 20 and any("truncated" in n for n in notes)
    frames, meta, notes = extract_frames(str(p))
    assert len(frames) == 40 and meta["width"] == 320


# ---- face / mouth
def test_no_face_handled():
    frames = [textured(i) for i in range(5)]
    r = extract_mouths(frames)
    assert r.missing_ratio == 1.0 and set(r.face_status) == {"no_face"}
    with pytest.raises(ValueError, match="No mouth"):
        fill_gaps(r.crops)


def test_fill_gaps_holds_last():
    a, b = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    out = fill_gaps([None, a, None, b, None])
    assert [int(o.mean()) for o in out] == [0, 0, 0, 1, 1]


# ---- recognition honesty
def test_no_fake_predictions():
    with pytest.raises(ModelUnavailableError):
        UnloadedRecognizer("checkpoint missing").transcribe([])


def test_manifest_speaker_leakage(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("video_path,reference,speaker,split\na.mp4,hi,s1,train\nb.mp4,yo,s1,test\n")
    with pytest.raises(ValueError, match="leakage"):
        load_manifest(str(m))
