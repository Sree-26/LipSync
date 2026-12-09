"""Drawing the live window: status line, face guide and the latest transcripts."""
from __future__ import annotations

import textwrap
from typing import Sequence

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def render_overlay(frame: np.ndarray, status: str, recording: bool, lines: Sequence[str], guide: bool = True) -> np.ndarray:
    """Return a copy of `frame` with the status bar, optional face guide and transcript panel drawn on."""
    out = frame.copy()
    h, w = out.shape[:2]
    if guide and not recording:
        cv2.ellipse(out, (w // 2, int(h * 0.46)), (int(w * 0.17), int(h * 0.30)), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
    bar = out.copy()
    cv2.rectangle(bar, (0, 0), (w, 34), (0, 0, 0), -1)
    out = cv2.addWeighted(bar, 0.55, out, 0.45, 0)
    if recording:
        cv2.circle(out, (20, 17), 8, (40, 40, 230), -1, cv2.LINE_AA)
    put_text(out, status, (38 if recording else 12, 23), 0.55, (255, 255, 255))
    wrapped: list[str] = []
    for line in lines:
        wrapped += textwrap.wrap(line, max(20, w // 11)) or [""]
    wrapped = wrapped[-4:]
    if wrapped:
        panel_h = 14 + 24 * len(wrapped)
        panel = out.copy()
        cv2.rectangle(panel, (0, h - panel_h), (w, h), (0, 0, 0), -1)
        out = cv2.addWeighted(panel, 0.6, out, 0.4, 0)
        for i, line in enumerate(wrapped):
            put_text(out, line, (12, h - panel_h + 24 + 24 * i), 0.62, (190, 235, 255))
    return out
