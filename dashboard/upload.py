from __future__ import annotations
import tempfile, time
from pathlib import Path
import numpy as np
import streamlit as st
from dashboard.common import card, pill, goto, get_recognizer
from modules.preprocessing import run_preprocessing
from modules.recognition import ModelUnavailableError, RecognitionError
from models.inference import run_inference
from utils.validators import VideoValidationError, validate_video_file
from utils import history


def render():
    st.markdown("## Upload a silent video")
    st.caption("MP4, AVI or MOV. One person facing the camera, mouth visible. Audio is ignored.")
    up = st.file_uploader("Drop a video here", type=["mp4", "avi", "mov"], label_visibility="collapsed")
    if up is None:
        card("No video yet. Drop a clip above to preview it and check its quality.")
        return
    suffix = Path(up.name).suffix.lower()
    tmp = Path(tempfile.gettempdir()) / f"lipsync_{abs(hash(up.name + str(up.size)))}{suffix}"
    tmp.write_bytes(up.getbuffer())
    try:
        meta = validate_video_file(tmp)
    except VideoValidationError as e:
        st.error(f"Can't use this video: {e}")
        return
    l, r = st.columns([1.3, 1])
    with l:
        st.video(str(tmp))
    with r:
        dur = f"{meta['duration_s']:.1f}s" if meta["duration_s"] else "unknown"
        card(f"<b>{up.name}</b><br>{meta['width']}×{meta['height']} · {meta['fps']:.1f} fps · {dur}<br>{meta['size_mb']:.1f} MB")
        if min(meta["width"], meta["height"]) < 240:
            st.warning("Low resolution: mouth detail may be limited.")

    use_sr = st.checkbox("Upscale low-resolution clips (bicubic; Real-ESRGAN not installed)", value=False)
    if not st.button("Process video", type="primary"):
        return

    bar, msg = st.progress(0.0), st.empty()
    t0 = time.perf_counter()
    rec_status, trans = "not run", None
    try:
        res = run_preprocessing(str(tmp), use_sr=use_sr,
                                progress=lambda p, m: (bar.progress(min(p, 0.85)), msg.write(m)))
    except (VideoValidationError, ValueError) as e:
        bar.empty(); msg.empty()
        st.error(f"Processing stopped: {e}")
        history.add({"file": up.name, "preprocess_ok": False, "quality": "-", "blur_mean": 0.0,
                     "recognition": "preprocess failed", "seconds": round(time.perf_counter() - t0, 2)})
        return
    msg.write("Recognising speech")
    if res.quality.overall == "severe":
        rec_status = "skipped (severe blur)"
        st.warning("Recognition skipped: the video is too blurry for a trustworthy result. Record a clearer clip.")
    elif res.mouth.missing_ratio > 0.4:
        rec_status = "skipped (mouth not found)"
        st.warning("Recognition skipped: the mouth was not found in enough frames.")
    else:
        try:
            trans = run_inference(get_recognizer(), res.enhanced_frames, res.meta['fps'])
            rec_status = "transcribed"
        except RecognitionError as e:
            rec_status = "could not recognise"
            st.warning(f"The model could not process this clip: {e}")
        except ModelUnavailableError as e:
            rec_status = "model unavailable"
            st.error(f"Quality analysis finished, but no transcription: {e}")
        except Exception as e:
            rec_status = "error"
            st.error(f"Recognition failed: {type(e).__name__}: {e}")
    bar.progress(1.0); msg.empty()
    secs = time.perf_counter() - t0
    st.session_state["last"] = {"res": res, "trans": trans, "file": up.name, "seconds": secs}
    history.add({"file": up.name, "preprocess_ok": True, "quality": res.quality.overall,
                 "blur_mean": round(res.quality.stats["mean"], 1), "recognition": rec_status,
                 "seconds": round(secs, 2)})
    st.success(f"Processed in {secs:.1f}s.")
    for w in res.warnings:
        st.info(w)
    c1, c2, _ = st.columns([1, 1, 2])
    c1.button("See quality analysis", on_click=goto, args=("Quality Analysis",))
    c2.button("See results", on_click=goto, args=("Results",))
