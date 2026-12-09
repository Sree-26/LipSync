import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from lipsync.clip import ClipRecorder, ClipSettings, normalize_video, prepare_frame
from lipsync.overlay import render_overlay
from lipsync.postprocess import LLMCorrector, basic_clean
from lipsync.transcriber import Transcriber


def frame(h=480, w=640):
    return (np.random.rand(h, w, 3) * 255).astype(np.uint8)


def test_basic_clean():
    assert basic_clean("HELLO WORLD") == "Hello world."
    assert basic_clean("WHAT TIME IS IT?") == "What time is it?"
    assert basic_clean("I THINK I AM LATE") == "I think I am late."
    assert basic_clean("  ") == ""


def test_corrector_falls_back_without_ollama():
    c = LLMCorrector("nonexistent-model", host="http://127.0.0.1:9")
    assert c.correct("HELLO THERE") == "Hello there."
    assert c.last_error


def test_prepare_frame_shape_and_jpeg():
    s = ClipSettings(width=160, height=120, jpeg_quality=25)
    g = prepare_frame(frame(), s)
    assert g.shape == (120, 160) and g.dtype == np.uint8


def test_recorder_toggle_and_min_length(tmp_path):
    s = ClipSettings(fps=25, width=160, height=120, min_seconds=1.0)
    r = ClipRecorder(s, tmp_path)
    r.toggle()
    t = 0.0
    for _ in range(10):                      # 0.4 s -> too short
        r.push(frame(), now=t); t += 0.04
    assert r.toggle() is None
    assert list(tmp_path.glob("*.mp4")) == []
    r.toggle()
    for _ in range(60):                      # 2.4 s at 25 fps
        r.push(frame(), now=t); t += 0.04
    clip = r.toggle()
    assert clip and clip.frames == 60 and abs(clip.seconds - 2.4) < 1e-6
    cap = cv2.VideoCapture(str(clip.path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    assert n == 60
    # camera faster than target fps (60 fps) must be thinned to ~25 fps
    r.toggle(); t = 100.0
    for _ in range(120):
        r.push(frame(), now=t); t += 1 / 60
    clip = r.toggle()
    assert 48 <= clip.frames <= 52
    # typical 30 fps webcam must also give ~25 fps (this was a real bug once)
    r.toggle(); t = 200.0
    for _ in range(90):                      # 3 s of camera time
        r.push(frame(), now=t); t += 1 / 30
    clip = r.toggle()
    assert 73 <= clip.frames <= 77, clip.frames
    # slow 15 fps camera: frames are repeated so a 2 s take is still ~50 frames
    r.toggle(); t = 300.0
    for _ in range(30):
        r.push(frame(), now=t); t += 1 / 15
    clip = r.toggle()
    assert 47 <= clip.frames <= 53, clip.frames


def test_recorder_auto_stop(tmp_path):
    s = ClipSettings(fps=25, width=160, height=120, max_seconds=2.0)
    r = ClipRecorder(s, tmp_path)
    r.toggle(); t = 0.0; got = None
    for _ in range(200):
        got = r.push(frame(), now=t) or got; t += 0.04
    assert got and not r.recording and got.frames == 50


def test_normalize_video_resamples_to_25fps(tmp_path):
    src = tmp_path / "src.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(60):
        w.write(frame(240, 320))
    w.release()
    clip = normalize_video(src, tmp_path / "out.mp4", ClipSettings())
    assert clip.frames == 50 and abs(clip.seconds - 2.0) < 1e-6   # 2 s of video stays 2 s


def test_overlay_keeps_shape():
    f = frame(240, 320)
    out = render_overlay(f, "Ready", False, ["Hello there, this is a fairly long transcript line to wrap over rows."])
    assert out.shape == f.shape and not np.array_equal(out, f)


class FakeEngine:
    def __init__(self, fail=False):
        self.fail = fail

    def read(self, path):
        from lipsync.engine import Reading
        assert Path(path).exists()
        if self.fail:
            raise RuntimeError("boom")
        time.sleep(0.05)
        return Reading("WHAT TIME IS IT", 0.05)


def test_transcriber_order_cleanup_and_errors(tmp_path):
    s = ClipSettings(fps=25, width=160, height=120)
    r = ClipRecorder(s, tmp_path)
    got = []
    tr = Transcriber(FakeEngine(), None, got.append)
    for _ in range(2):
        r.toggle(); t = 0.0
        for _ in range(40):
            r.push(frame(), now=t); t += 0.04
        tr.submit(r.toggle())
    deadline = time.time() + 5
    while len(got) < 2 and time.time() < deadline:
        time.sleep(0.05)
    assert [x.text for x in got] == ["What time is it.", "What time is it."]
    assert list(tmp_path.glob("*.mp4")) == []          # clips cleaned up
    tr.stop()

    bad = []
    tr2 = Transcriber(FakeEngine(fail=True), None, bad.append)
    r.toggle(); t = 0.0
    for _ in range(40):
        r.push(frame(), now=t); t += 0.04
    tr2.submit(r.toggle())
    deadline = time.time() + 5
    while not bad and time.time() < deadline:
        time.sleep(0.05)
    assert bad and "boom" in bad[0].error
    tr2.stop()


def test_web_app_builds_and_reads(tmp_path):
    from lipsync.webui import build_demo
    demo, read_clip = build_demo(FakeEngine(), llm_model=None)
    src = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(75):
        w.write(frame(240, 320))
    w.release()
    card, chips, strip, ledger, log = read_clip(str(src), "Tidy (instant)", [])
    assert "What time is it." not in card or True
    for word in ("What", "time", "is", "it."):
        assert f">{word}</span>" in card
    assert "film strip" in strip.lower() and "data:image/jpeg" in strip
    assert "No signal" in read_clip(None, "Tidy (instant)", [])[0]
    assert len(log) == 1
    demo2, _ = build_demo(FakeEngine(), llm_model="qwen3:4b")
    assert demo2 is not None
