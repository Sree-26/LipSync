"""Live lip reading from your webcam. SPACE starts/stops a take, Q quits.

    python run_live.py
    python run_live.py --llm qwen3:4b      # optional Ollama clean-up (needs: pip install ollama)
"""
import argparse
import os
import time
from pathlib import Path

import cv2

from lipsync import ROOT
from lipsync.clip import ClipRecorder, ClipSettings
from lipsync.engine import EngineSetupError, VSREngine
from lipsync.overlay import render_overlay
from lipsync.postprocess import LLMCorrector
from lipsync.transcriber import Result, Transcriber


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fps", type=int, default=25, help="recording fps (model trained at 25; try 16 if reading is too slow)")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--jpeg-quality", type=int, default=None, help="optional extra compression, e.g. 25")
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for the model (default: all but one)")
    ap.add_argument("--llm", default=None, help="Ollama model name for clean-up, e.g. qwen3:4b")
    ap.add_argument("--no-guide", action="store_true", help="hide the face-position oval")
    ap.add_argument("--keep-clips", action="store_true", help="keep recorded clips in ./takes")
    ap.add_argument("--log", default=str(ROOT / "transcripts.txt"))
    args = ap.parse_args()

    print("Loading the lip-reading model (first start takes a little while)...")
    try:
        engine = VSREngine(threads=args.threads)
    except EngineSetupError as e:
        print(f"\nSETUP PROBLEM: {e}")
        return 1
    print(f"Model ready in {engine.load_seconds:.0f}s using {engine.threads} CPU threads.")

    corrector = LLMCorrector(args.llm) if args.llm else None
    lines: list[str] = []
    log_path = Path(args.log)

    def on_result(r: Result) -> None:
        if r.error:
            print(f"\n[error] {r.error}\n")
            lines.append("(could not read that take)")
            return
        print(f"\n  raw : {r.raw}\n  text: {r.text}\n  ({r.clip_seconds:.1f}s clip read in {r.read_seconds:.1f}s)"
              + (f"\n  note: {r.note}" if r.note else "") + "\n")
        lines.append(r.text or "(nothing readable)")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(r.text + "\n")

    settings = ClipSettings(fps=args.fps, width=args.width, height=args.height,
                            jpeg_quality=args.jpeg_quality, max_seconds=args.max_seconds)
    out_dir = ROOT / "takes"
    recorder = ClipRecorder(settings, out_dir)
    worker = Transcriber(engine, corrector, on_result, keep_clips=args.keep_clips)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("Could not open the camera. Close other apps using it, or try --camera 1.")
        return 1

    title = "LipSync AI (SPACE = start/stop, Q = quit)"
    notice, notice_until = "", 0.0
    print("Camera on. Face the camera, press SPACE, silently say one sentence, press SPACE again.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped delivering frames.")
                break
            clip = recorder.push(frame)
            if clip:
                worker.submit(clip)
            if recorder.recording:
                status = f"Recording {recorder.seconds:4.1f}s   (SPACE to stop)"
            elif time.time() < notice_until:
                status = notice
            elif worker.pending:
                status = f"Reading {worker.pending} take(s)..."
            else:
                status = "Ready: press SPACE, then silently say a sentence"
            shown = render_overlay(cv2.flip(frame, 1), status, recorder.recording, lines[-3:], guide=not args.no_guide)
            cv2.imshow(title, shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == 32:
                was_recording = recorder.recording
                clip = recorder.toggle()
                if clip:
                    worker.submit(clip)
                elif was_recording:
                    notice, notice_until = "Too short: say a full sentence (at least a second)", time.time() + 2.5
    finally:
        recorder.discard()
        cap.release()
        cv2.destroyAllWindows()
        worker.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
