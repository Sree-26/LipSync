"""Download the pretrained lip-reading model (about 1 GB) into engine/benchmarks/. Safe to re-run."""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lipsync.engine import WEIGHT_FILES  # noqa: E402

BASES = {
    "benchmarks/LRS3/models/LRS3_V_WER19.1/": "https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/main/",
    "benchmarks/LRS3/language_models/lm_en_subword/": "https://huggingface.co/Amanvir/lm_en_subword/resolve/main/",
}


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "lipsync-live/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    tmp.replace(dest)
    print()


def main() -> int:
    engine = ROOT / "engine"
    for rel in WEIGHT_FILES:
        dest = engine / rel
        if dest.is_file() and dest.stat().st_size > 1000:
            print(f"ok   {rel}")
            continue
        base = next(v for k, v in BASES.items() if rel.startswith(k))
        print(f"get  {rel}")
        try:
            fetch(base + dest.name, dest)
        except Exception as e:  # noqa: BLE001
            print(f"\nFAILED: {e}\nCheck your internet connection, or download the file in a browser from\n  {base + dest.name}\nand save it as\n  {dest}")
            return 1
    print("\nAll model files are in place. Next: python check.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
