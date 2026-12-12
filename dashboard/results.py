from __future__ import annotations
import streamlit as st
from dashboard.common import card, pill
from modules.transcription import describe, as_txt, LIMITATIONS


def render():
    st.markdown("## Recognition results")
    last = st.session_state.get("last")
    if not last:
        card("No results yet. Process a video to see its transcription here.")
        return
    t = last["trans"]
    if t is None:
        st.warning("This run produced no transcription (see the message on the Upload page: model not loaded, "
                   "severe blur, or mouth not found).")
        st.caption(f"File: {last['file']} · total time {last['seconds']:.1f}s")
        return
    status, msg = describe(t)
    {"ok": st.success, "empty": st.warning, "uncertain": st.warning}[status](msg)
    st.markdown(f'<div class="ls-card"><div class="ls-transcript">{t.text or "(empty)"}</div></div>', unsafe_allow_html=True)
    st.code(t.text, language=None)    # built-in copy button
    c = st.columns(3)
    c[0].metric("Model", t.model_name)
    c[1].metric("Inference time", f"{t.inference_s:.2f}s")
    c[2].metric("Confidence", f"{t.confidence:.0%}" if t.confidence is not None else "not provided")
    st.download_button("Download TXT", as_txt(t), file_name="transcription.txt")
    st.caption(LIMITATIONS)
