from __future__ import annotations
import platform
import numpy as np
import streamlit as st
import cv2, mediapipe
from dashboard.common import card, metric, pill, goto, get_recognizer, recognizer_ready
from utils import history

HERO_SVG = """<svg viewBox="0 0 360 260" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Lip landmarks">
<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#3b82f6"/><stop offset=".6" stop-color="#8b5cf6"/><stop offset="1" stop-color="#22d3ee"/></linearGradient></defs>
<path d="M40 130 C90 70 150 85 180 100 C210 85 270 70 320 130 C270 195 210 205 180 205 C150 205 90 195 40 130Z" fill="rgba(139,92,246,.12)" stroke="url(#g)" stroke-width="3"/>
<path d="M60 132 C120 150 240 150 300 132" fill="none" stroke="url(#g)" stroke-width="2.5"/>
<g fill="#22d3ee">%s</g>
<path d="M20 232 L60 232 L75 210 L95 250 L115 222 L140 232 L340 232" fill="none" stroke="rgba(154,166,196,.5)" stroke-width="1.5"/>
</svg>"""
_pts = [(40,130),(75,98),(115,86),(150,92),(180,100),(210,92),(245,86),(285,98),(320,130),(285,170),(245,190),(210,200),(180,205),(150,200),(115,190),(75,170)]
HERO = HERO_SVG % "".join(f'<circle cx="{x}" cy="{y}" r="4"/>' for x, y in _pts)


def render():
    st.markdown(f"""<div class="ls-hero"><div>
      <div class="ls-brand">LipSync AI</div>
      <h1>Turning Silent Movements into Meaningful Words.</h1>
      <p>Read lip movements from silent video. LipSync AI checks how blurry each frame is, enhances only what can
      be recovered, tracks the mouth, and sends clean mouth sequences to a visual-only speech model. No audio is ever used.</p>
      </div><div class="ls-card">{HERO}</div></div>""", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1, 2])
    c1.button("Start lip reading", on_click=goto, args=("Upload Video",), use_container_width=True)
    c2.button("Open live camera", on_click=goto, args=("Live Lip Reading",), use_container_width=True)

    st.markdown("### Overview")
    rec = history.load()
    ok = [r for r in rec if r.get("preprocess_ok")]
    avg_blur = f"{np.mean([r['blur_mean'] for r in ok]):.0f}" if ok else "–"
    m = st.columns(4)
    with m[0]: metric("Videos processed", str(len(rec)))
    with m[1]: metric("Average blur score", avg_blur)
    with m[2]: metric("Preprocessed successfully", str(len(ok)))
    with m[3]: metric("Recognition", "Ready" if recognizer_ready() else "Model not loaded")

    a, b = st.columns([1.4, 1])
    with a:
        st.markdown("#### Recent activity")
        if rec:
            st.dataframe(rec[-8:][::-1], use_container_width=True, hide_index=True,
                         column_order=["time", "file", "quality", "blur_mean", "recognition", "seconds"])
        else:
            card("No videos processed yet. Upload a silent clip to see activity here.")
    with b:
        st.markdown("#### System")
        r = get_recognizer()
        mdl = pill("Loaded", "ls-ok") if r.name != "none" else pill("Not loaded", "ls-warn")
        card(f"Model {mdl}<br><span style='color:#9aa6c4;font-size:.85rem'>{getattr(r, 'reason', r.name)}</span><br><br>"
             f"OpenCV {cv2.__version__} · MediaPipe {mediapipe.__version__}<br>Python {platform.python_version()}")

    st.markdown("### How it works")
    cols = st.columns(4)
    steps = [("Check quality", "Laplacian blur score on the full frame and the mouth."),
             ("Enhance carefully", "Clear video is untouched. Severe blur is flagged, never faked."),
             ("Track the mouth", "MediaPipe landmarks give aligned, stable mouth crops."),
             ("Recognise", "A pretrained visual-only model turns the crops into text.")]
    for col, (t, d) in zip(cols, steps):
        with col: card(f"<b>{t}</b><br><span style='color:#9aa6c4'>{d}</span>")
