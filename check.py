"""Step-by-step health check. Run this first:  python check.py   (add --clip some.mp4 to time a real reading)"""
import argparse
import os
import sys
import time

OK, BAD, WARN = "[ ok ]", "[FAIL]", "[warn]"
failed = False


def step(label, fn):
    global failed
    try:
        msg = fn()
        print(f"{OK} {label}" + (f": {msg}" if msg else ""))
        return True
    except Exception as e:  # noqa: BLE001
        failed = True
        print(f"{BAD} {label}: {e}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", help="a video of someone speaking, to time one reading")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    v = sys.version_info
    print(f"{OK if v[:2] in ((3, 10), (3, 11)) else WARN} Python {v.major}.{v.minor}.{v.micro} (3.10 or 3.11 recommended)")

    def torch_check():
        import torch
        import torchvision
        torchvision.io.read_video  # noqa: B018 - must exist in this torchvision version
        return f"torch {torch.__version__}, torchvision {torchvision.__version__}, {os.cpu_count()} CPU threads, cuda={torch.cuda.is_available()}"
    step("PyTorch + torchvision video reader", torch_check)

    def mp_check():
        import mediapipe as mp
        mp.solutions.face_detection.FaceDetection(model_selection=1)
        return f"mediapipe {mp.__version__} (old 'solutions' API present)"
    if not step("MediaPipe face detection", mp_check):
        print('       fix: pip install mediapipe==0.10.21 "numpy<2" opencv-contrib-python==4.9.0.80 opencv-python==4.9.0.80')

    def cam_check():
        import cv2
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError("camera did not return a frame (close other apps using it, or try --camera 1)")
        return f"{frame.shape[1]}x{frame.shape[0]} frame received"
    step("Webcam", cam_check)

    from lipsync.engine import VSREngine, missing_files

    def files_check():
        m = missing_files()
        if m:
            raise RuntimeError("missing " + ", ".join(m) + "  ->  run: python scripts/download_weights.py")
        return "all model files present"
    if not step("Model files", files_check):
        return 1

    holder = {}

    def load_check():
        holder["e"] = VSREngine()
        return f"loaded in {holder['e'].load_seconds:.0f}s with {holder['e'].threads} threads"
    if not step("Load lip-reading model", load_check):
        return 1

    if args.clip:
        def read_check():
            r = holder["e"].read(args.clip)
            return f"{r.seconds:.1f}s to read -> {r.raw!r}"
        step("Read your clip", read_check)
    else:
        print(f"{WARN} No --clip given, so reading speed was not timed. Try: python check.py --clip yourvideo.mp4")

    def llm_check():
        import ollama
        names = [m.get("model") or m.get("name") for m in ollama.Client().list().get("models", [])]
        return "Ollama running, models: " + (", ".join(map(str, names)) or "none pulled yet")
    try:
        llm_check_msg = llm_check()
        print(f"{OK} Optional AI clean-up: {llm_check_msg}")
    except Exception:  # noqa: BLE001
        print(f"{WARN} Optional AI clean-up not available (fine: the app works without it)")

    print("\nEverything needed is working." if not failed else "\nFix the [FAIL] lines above, then run check.py again.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
