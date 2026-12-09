"""The Gradio web app: record or upload a silent clip, read it, show the words on a title card."""
from __future__ import annotations

import base64
import datetime
import html
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .clip import ClipSettings, normalize_video
from .postprocess import LLMCorrector, basic_clean
from .theme import CSS, HEAD, build_theme

SETTINGS = ClipSettings()

HERO = ('<div class="hero"><h1>LipSync AI</h1>'
        '<p>The silent reading room. Face the camera in good light, say one sentence without making a sound, '
        'and the words appear on a title card.</p></div>')
FOOT = ('<div class="foot">Lip reading is guesswork: many sounds look identical on the lips, and this model works best on a clear, '
        'front-facing speaker. Expect wrong words, especially for names and short phrases. It is a visual speech recogniser, '
        'not a sign-language translator, and it should support captions and interpreters, never replace them.</div>')


def sepia_uri(g: np.ndarray) -> str:
    lo, hi = np.percentile(g, (1, 99))
    g = np.clip((g.astype(np.float32) - lo) / (hi - lo + 1e-5), 0, 1)
    bgr = (np.clip(np.stack([g * 0.55, g * 0.80, g], -1), 0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def screen_off(msg: str = "The screen is dark. Record or upload a clip, then press Roll the reel.") -> str:
    return f'<div class="cardwrap"><div class="screenoff"><div class="nosig">No signal</div><p>{html.escape(msg)}</p></div></div>'


def card_html(text: str, raw: str, note: Optional[str]) -> str:
    ws = text.split()
    body = ("".join(f'<span class="w" style="animation-delay:{0.2 * i:.2f}s">{html.escape(w)}</span> ' for i, w in enumerate(ws))
            if ws else '<span class="w dim">The lips said nothing the model could read.</span>')
    size = "font-size:clamp(20px,3.2vw,36px)" if len(ws) > 14 else ""
    out = (f'<div class="cardwrap"><div class="intertitle"><div class="orn">❦ ❦ ❦</div>'
           f'<div class="it-text" style="{size}">{body}</div><div class="orn sm">read from the silent reel</div></div></div>')
    out += f'<div class="rawline">raw model output: <b>{html.escape(raw.lower() or "(empty)")}</b></div>'
    if note:
        out += f'<div class="note">{html.escape(note)}</div>'
    return out


def chips_html(items) -> str:
    return '<div class="chips">' + "".join(f'<span class="chip">{k} <b>{html.escape(str(v))}</b></span>' for k, v in items) + "</div>"


def strip_html(video_path: Path, n: int = 8) -> str:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f)
    cap.release()
    if not frames:
        return ""
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    figs = "".join(f'<figure><img src="{sepia_uri(frames[i])}" alt="frame {i}"/><figcaption>frame {i}</figcaption></figure>' for i in idx)
    return ('<div class="ptitle">Film strip: the frames the model received</div>'
            f'<div class="strip"><div class="holes"></div><div class="frames">{figs}</div><div class="holes"></div></div>')


def ledger_html(log) -> str:
    if not log:
        return '<p class="ledger-empty">No reels rolled yet.</p>'
    return '<ol class="ledger">' + "".join(
        f'<li><span class="lt">{html.escape(t)}</span> “{html.escape(x or "(nothing)")}”</li>' for t, x in log[::-1]) + "</ol>"


def build_demo(engine, llm_model: Optional[str] = None):
    """Returns (gradio Blocks, read_clip function). `engine` needs a .read(path) -> object with .raw/.seconds."""
    import gradio as gr

    corrector = LLMCorrector(llm_model) if llm_model else None
    tidy, ai = "Tidy (instant)", f"AI clean-up ({llm_model})"

    def read_clip(video, mode, log):
        log = list(log or [])
        if video is None:
            return screen_off("No clip loaded. Record yourself or upload a short video."), "", "", ledger_html(log), log
        workdir = Path(tempfile.mkdtemp(prefix="lipsync_"))
        try:
            clip = normalize_video(video, workdir / "clip.mp4", SETTINGS)
            if clip.seconds < 1.0:
                return screen_off("The clip is shorter than a second. Say a full sentence."), "", "", ledger_html(log), log
            reading = engine.read(clip.path)
            note = None
            if corrector is not None and mode == ai:
                text = corrector.correct(reading.raw)
                if corrector.last_error:
                    note = "AI clean-up was skipped: " + corrector.last_error
            else:
                text = basic_clean(reading.raw)
            chips = chips_html([("clip", f"{clip.seconds:.1f}s"), ("read in", f"{reading.seconds:.1f}s"),
                                ("speed", f"{reading.seconds / max(clip.seconds, 0.1):.1f}x clip length"), ("device", "CPU")])
            strip = strip_html(clip.path)
        except Exception as e:  # noqa: BLE001
            return screen_off(f"The projector jammed: {e}"), "", "", ledger_html(log), log
        log.append((datetime.datetime.now().strftime("%H:%M:%S"), text))
        log = log[-8:]
        return card_html(text, reading.raw, note), chips, strip, ledger_html(log), log

    with gr.Blocks(theme=build_theme(gr), css=CSS, head=HEAD, title="LipSync AI: The Silent Reading Room") as demo:
        gr.HTML(HERO)
        log_state = gr.State([])
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                gr.HTML('<div class="ptitle">Projection booth</div>')
                video = gr.Video(label="Silent reel", sources=["webcam", "upload"], height=300)
                mode = gr.Radio([tidy, ai], value=tidy, label="Text clean-up", visible=bool(llm_model),
                                info="The AI option needs Ollama running locally and is slower on a CPU.")
                go = gr.Button("Roll the reel", variant="primary", elem_id="roll")
            with gr.Column(scale=7):
                gr.HTML('<div class="ptitle">The screen</div>')
                card = gr.HTML(screen_off())
                stats = gr.HTML()
                strip = gr.HTML()
        with gr.Accordion("Reel log", open=False):
            ledger = gr.HTML(ledger_html([]))
        gr.HTML(FOOT)
        go.click(read_clip, [video, mode, log_state], [card, stats, strip, ledger, log_state])
    return demo, read_clip
