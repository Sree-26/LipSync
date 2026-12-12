from __future__ import annotations
import streamlit as st
from pathlib import Path

CSS = Path(__file__).resolve().parents[1] / "assets" / "styles" / "theme.css"


def inject_css():
    st.markdown(f"<style>{CSS.read_text()}</style>", unsafe_allow_html=True)


def card(html: str):
    st.markdown(f'<div class="ls-card">{html}</div>', unsafe_allow_html=True)


def metric(label: str, value: str):
    card(f'<div class="ls-metric"><div class="v">{value}</div><div class="k">{label}</div></div>')


def pill(text: str, kind: str = "") -> str:
    return f'<span class="ls-pill {kind}">{text}</span>'


def goto(page: str):
    st.session_state["page"] = page


@st.cache_resource(show_spinner=False)
def get_recognizer():
    from models.model_loader import load_recognizer
    return load_recognizer()


def recognizer_ready() -> bool:
    return get_recognizer().name != "none"
