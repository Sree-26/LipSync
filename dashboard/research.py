from __future__ import annotations
import json
import plotly.graph_objects as go
import streamlit as st
from dashboard.common import card
from dashboard.quality import _layout
from evaluation.wer import wer
from evaluation.cer import cer
from config import CONFIG

RESULTS = CONFIG.data_dir / "results" / "experiments.json"


def render():
    st.markdown("## Research and evaluation")
    st.markdown("### WER / CER calculator")
    c1, c2 = st.columns(2)
    ref = c1.text_area("Reference (ground truth)", height=90)
    hyp = c2.text_area("Model output", height=90)
    if ref.strip():
        st.write(f"**WER:** {wer(ref, hyp):.1%} · **CER:** {cer(ref, hyp):.1%}")
    else:
        st.caption("Enter a reference sentence to compute the error rates.")

    st.markdown("### Enhancement experiments")
    if not RESULTS.exists():
        card("No experiment results yet. Run <code>evaluation.experiments.run_experiments(...)</code> with a real model "
             f"and a labelled test manifest; results are saved to <code>{RESULTS.name}</code> and charted here. "
             "Nothing is shown until real numbers exist.")
    else:
        data = json.loads(RESULTS.read_text())
        names = list(data)
        fig = go.Figure()
        fig.add_bar(x=names, y=[data[n]["wer"] * 100 for n in names], name="WER %", marker_color="#3b82f6")
        fig.add_bar(x=names, y=[data[n]["cer"] * 100 for n in names], name="CER %", marker_color="#22d3ee")
        fig.update_layout(barmode="group", title="Error rate by preprocessing condition (lower is better)")
        st.plotly_chart(_layout(fig, 380), use_container_width=True)
        st.dataframe(data, use_container_width=True)
        st.caption(f"Evaluated on n={next(iter(data.values()))['n']} test clips.")
    last = st.session_state.get("last")
    if last:
        s = last["res"].quality.scores
        h = go.Figure(go.Histogram(x=s, nbinsx=25, marker_color="#8b5cf6"))
        h.update_layout(title="Blur scores of the last processed video")
        st.plotly_chart(_layout(h, 260), use_container_width=True)
