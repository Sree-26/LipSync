"""LipSync AI – Streamlit entry point.  Run:  python -m streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="LipSync AI", page_icon="👄", layout="wide")

from dashboard import home, upload, quality, results, research, about, live
from dashboard.common import inject_css

PAGES = {"Home": home, "Upload Video": upload, "Live Lip Reading": live,
         "Quality Analysis": quality, "Results": results, "Research": research, "About": about}

inject_css()
st.session_state.setdefault("page", "Home")
with st.sidebar:
    st.markdown('<div class="ls-brand">LipSync AI</div><div style="color:#9aa6c4;font-size:.85rem;margin-bottom:1rem">'
                'Blur-aware lip reading</div>', unsafe_allow_html=True)
    st.radio("Navigate", list(PAGES), key="page", label_visibility="collapsed")
    st.caption("Lip reading is a best-effort guess, not a transcript.")
PAGES[st.session_state["page"]].render()
