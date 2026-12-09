"""Background worker: reads clips one at a time so the camera window never freezes."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .clip import Clip
from .postprocess import basic_clean


@dataclass
class Result:
    raw: str
    text: str
    clip_seconds: float
    read_seconds: float
    total_seconds: float
    error: Optional[str] = None
    note: Optional[str] = None      # e.g. why the LLM cleanup was skipped


class Transcriber:
    def __init__(self, engine, corrector=None, on_result: Optional[Callable[[Result], None]] = None,
                 keep_clips: bool = False):
        self.engine, self.corrector, self.on_result, self.keep_clips = engine, corrector, on_result, keep_clips
        self.results: List[Result] = []
        self._q: "queue.Queue[Optional[Clip]]" = queue.Queue()
        self._busy = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def pending(self) -> int:
        return self._q.qsize() + (1 if self._busy else 0)

    def submit(self, clip: Clip) -> None:
        self._q.put(clip)

    def stop(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=2)

    def _run(self) -> None:
        while True:
            clip = self._q.get()
            if clip is None:
                return
            self._busy = True
            t0 = time.time()
            try:
                reading = self.engine.read(clip.path)
                note = None
                if self.corrector is not None:
                    text = self.corrector.correct(reading.raw)
                    if getattr(self.corrector, "last_error", None):
                        note = "LLM cleanup skipped: " + self.corrector.last_error
                else:
                    text = basic_clean(reading.raw)
                res = Result(reading.raw, text, clip.seconds, reading.seconds, time.time() - t0, note=note)
            except Exception as e:  # noqa: BLE001
                res = Result("", "", clip.seconds, 0.0, time.time() - t0, error=f"{type(e).__name__}: {e}")
            finally:
                if not self.keep_clips:
                    clip.path.unlink(missing_ok=True)
                self._busy = False
            self.results.append(res)
            if self.on_result:
                self.on_result(res)
