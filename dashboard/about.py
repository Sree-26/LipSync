from __future__ import annotations
import streamlit as st
from dashboard.common import card


def render():
    st.markdown("## About LipSync AI")
    st.write("Blur-aware visual speech recognition: silent video in, text out, with video quality checked first.")
    a, b = st.columns(2)
    with a:
        card("<b>Problem</b><br>Audio speech recognition fails when audio is missing or unreliable. Lip reading can help, "
             "but blur, low resolution and poor light hurt it badly.")
    with b:
        card("<b>Approach</b><br>Score sharpness (full frame and mouth), enhance only what is recoverable, crop and align "
             "the mouth, then run a pretrained visual-only model.")
    st.markdown("### Pipeline")
    st.code("Video → frames → blur score → adaptive enhancement → MediaPipe mouth crop → VSR model → text", language=None)
    st.markdown("### Technologies")
    st.write("Python, OpenCV, MediaPipe FaceMesh, PyTorch (model phase), Streamlit, Plotly.")
    st.markdown("### Limitations")
    st.write("- Lip reading is ambiguous and much less accurate than audio recognition.\n"
             "- Works best with one front-facing speaker and a visible mouth; side views, masks, heavy blur or tiny faces degrade results.\n"
             "- Severe blur is flagged, not repaired. Enhancement cannot recover lost detail.\n"
             "- Blur thresholds need calibration on your own footage.\n"
             "- Live mode is rolling clip-based, not word-by-word.")
    st.markdown("### Future work")
    st.write("Real-ESRGAN integration, fine-tuning on blurred data, speaker-independent benchmarks on LRS3.")
