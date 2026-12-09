"""The web app (silent-cinema theme). Opens in your browser on this computer.

    python run_web.py
    python run_web.py --llm qwen3:4b --share
"""
import argparse

from lipsync.engine import EngineSetupError, VSREngine
from lipsync.webui import build_demo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default=None, help="Ollama model for optional clean-up, e.g. qwen3:4b")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public link (your webcam video goes through it)")
    args = ap.parse_args()
    print("Loading the lip-reading model...")
    try:
        engine = VSREngine(threads=args.threads)
    except EngineSetupError as e:
        print(f"\nSETUP PROBLEM: {e}")
        return 1
    print(f"Model ready in {engine.load_seconds:.0f}s.")
    demo, _ = build_demo(engine, args.llm)
    demo.queue(max_size=4).launch(server_name="127.0.0.1", server_port=args.port, inbrowser=True, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
