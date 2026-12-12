from __future__ import annotations
import cv2, numpy as np
import plotly.graph_objects as go
import streamlit as st
from dashboard.common import card, metric, pill
from config import CONFIG

COL = {"clear": "#34d399", "moderate": "#fbbf24", "severe": "#f87171"}


def _layout(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c9d2ee"),
                      xaxis=dict(gridcolor="rgba(255,255,255,.06)"), yaxis=dict(gridcolor="rgba(255,255,255,.06)"))
    return fig


def render():
    st.markdown("## Video quality analysis")
    last = st.session_state.get("last")
    if not last:
        card("Nothing to analyse yet. Process a video on the Upload page first.")
        return
    q, plan, res = last["res"].quality, last["res"].plan, last["res"]
    kind = {"clear": "ls-ok", "moderate": "ls-warn", "severe": "ls-bad"}[q.overall]
    st.markdown(f"{pill('Overall: ' + q.overall, kind)} {pill('Calibrated' if q.calibrated else 'Uncalibrated thresholds', '' if q.calibrated else 'ls-warn')}",
                unsafe_allow_html=True)
    m = st.columns(4)
    with m[0]: metric("Mean blur score", f"{q.stats['mean']:.0f}")
    with m[1]: metric("Clear frames", f"{q.stats['clear_pct']:.0f}%")
    with m[2]: metric("Moderate", f"{q.stats['moderate_pct']:.0f}%")
    with m[3]: metric("Severe", f"{q.stats['severe_pct']:.0f}%")

    x = list(range(len(q.scores)))
    fig = go.Figure(go.Scatter(x=x, y=q.scores, mode="lines+markers", line=dict(color="#7c8cff", width=1.5),
                               marker=dict(size=6, color=[COL[c] for c in q.categories])))
    fig.add_hline(y=CONFIG.blur.clear_threshold, line_dash="dot", line_color="#34d399", annotation_text="clear")
    fig.add_hline(y=CONFIG.blur.severe_threshold, line_dash="dot", line_color="#f87171", annotation_text="severe")
    fig.update_layout(title="Sharpness per frame (higher is sharper)")
    st.plotly_chart(_layout(fig), use_container_width=True)
    h = go.Figure(go.Histogram(x=q.scores, nbinsx=25, marker_color="#8b5cf6"))
    h.update_layout(title="Blur score distribution")
    st.plotly_chart(_layout(h, 260), use_container_width=True)

    st.markdown("### Original vs enhanced")
    st.write(f"**Technique:** {', '.join(plan.steps) if plan.steps else 'none'}  \n{plan.reason}")
    if plan.applied:
        i = st.slider("Frame", 0, len(res.original_frames) - 1, len(res.original_frames) // 2)
        a, b = res.original_frames[i], res.enhanced_frames[i]
        if a.shape != b.shape:
            a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_CUBIC)
        pos = st.slider("Reveal enhanced ← →", 0, 100, 50)
        cut = int(a.shape[1] * pos / 100)
        comp = np.concatenate([a[:, :cut], b[:, cut:]], axis=1)
        comp[:, max(cut - 1, 0):cut + 1] = (255, 255, 255)
        st.image(comp[..., ::-1], caption="Left: original · Right: enhanced", use_container_width=True)
    else:
        st.caption("No enhancement was applied, so there is nothing to compare.")
    st.markdown("### Mouth crops fed to the model")
    idx = np.linspace(0, len(res.mouth_enhanced) - 1, min(8, len(res.mouth_enhanced))).astype(int)
    cols = st.columns(len(idx))
    for c, j in zip(cols, idx):
        c.image(res.mouth_enhanced[j][..., ::-1], caption=f"#{j}")
