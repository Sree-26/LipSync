"""Live lip reading (local webcam). Rolling clip-based: every CLIP_S seconds the buffered mouth
crops go to the model, so output is delayed by about one clip length. Not word-by-word."""
from __future__ import annotations
import time
import streamlit as st
from dashboard.common import card, pill, get_recognizer
from modules.video_input import webcam_available, WebcamCapture
from modules.face_detection import FaceDetector
from modules.mouth_extraction import extract_mouths, fill_gaps
from modules.recognition import ModelUnavailableError, RecognitionError
from models.inference import run_inference

CLIP_S = 3.0
S = st.session_state


def _init():
    S.setdefault("live_running", False); S.setdefault("live_paused", False)
    S.setdefault("live_text", []); S.setdefault("live_msg", "Camera is off.")


def render():
    _init()
    st.markdown("## Live lip reading")
    st.caption(f"Rolling recognition: text appears about {CLIP_S:.0f}s after you speak, one clip at a time. "
               "Works only when Streamlit runs on the machine with the webcam.")
    b = st.columns(5)
    if b[0].button("Start camera", disabled=S.live_running and not S.live_paused):
        if not webcam_available():
            S.live_running = False; S.live_msg = "Webcam unavailable: check permissions or close other apps using it."
        else:
            S.live_running, S.live_paused, S.live_msg = True, False, "Running."
    if b[1].button("Pause", disabled=not S.live_running or S.live_paused):
        S.live_paused = True; S.live_msg = "Paused."
    if b[2].button("Resume", disabled=not (S.live_running and S.live_paused)):
        S.live_paused = False; S.live_msg = "Running."
    if b[3].button("Stop camera", disabled=not S.live_running):
        S.live_running = S.live_paused = False; S.live_msg = "Camera is off."
    if b[4].button("Clear text"):
        S.live_text = []

    left, right = st.columns([1.3, 1])
    frame_slot, status_slot = left.empty(), left.empty()
    with right:
        st.markdown("#### Transcription")
        out_slot = st.empty()
        card_ = st.empty()
    out_slot.markdown('<div class="ls-card ls-transcript">' + (" ".join(S.live_text) or "…") + "</div>", unsafe_allow_html=True)

    rec = get_recognizer()
    if rec.name == "none":
        card_.warning(f"Model not loaded, so face and mouth tracking run but no text is produced. {rec.reason}")
    if S.live_msg and not S.live_running:
        left.info(S.live_msg)
    if not (S.live_running and not S.live_paused):
        return

    det = FaceDetector(max_faces=2)
    buf, t_clip, tried_model = [], time.time(), False
    try:
        with WebcamCapture() as cam:
            while True:
                f = cam.read()
                if f is None:
                    status_slot.error("Lost the camera feed."); S.live_running = False; break
                r = det.detect(f)
                frame_slot.image(f[..., ::-1], channels="RGB", use_container_width=True)
                face = {"ok": ("Face detected", "ls-ok"), "multiple_faces": ("Multiple faces: tracking largest", "ls-warn"),
                        "no_face": ("No face", "ls-bad")}[r.status]
                status_slot.markdown(pill("Camera on", "ls-ok") + " " + pill(face[0], face[1]) + " " +
                                     pill("Mouth tracked" if r.landmarks is not None else "No mouth", "ls-ok" if r.landmarks is not None else "ls-bad"),
                                     unsafe_allow_html=True)
                buf.append(f)
                if time.time() - t_clip >= CLIP_S:
                    t_clip_start = t_clip
                    clip, buf, t_clip = buf, [], time.time()
                    if rec.name == "none":
                        continue
                    status_slot.markdown(pill("Model processing…", "ls-warn"), unsafe_allow_html=True)
                    try:
                        t = run_inference(rec, clip, max(1.0, len(clip) / max(time.time() - t_clip_start, 0.1)))
                        if t.text.strip():
                            S.live_text.append(t.text.strip())
                            out_slot.markdown('<div class="ls-card ls-transcript">' + " ".join(S.live_text) + "</div>", unsafe_allow_html=True)
                    except RecognitionError as e:
                        card_.warning(f"Skipped a clip: {e}")
                    except ModelUnavailableError as e:
                        card_.error(str(e))
                    except Exception as e:
                        card_.error(f"Recognition error: {type(e).__name__}: {e}")
    except RuntimeError as e:
        S.live_running = False; left.error(str(e))
    finally:
        det.close()
