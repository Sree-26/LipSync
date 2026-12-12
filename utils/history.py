"""Persistent log of REAL processing runs (powers dashboard metrics; no fabricated stats)."""
from __future__ import annotations
import json, time
from config import CONFIG

_PATH = CONFIG.data_dir / "history.json"


def load() -> list:
    try:
        return json.loads(_PATH.read_text())
    except Exception:
        return []


def add(record: dict) -> None:
    rec = load()
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec.append(record)
    CONFIG.data_dir.mkdir(parents=True, exist_ok=True)
    _PATH.write_text(json.dumps(rec[-500:], indent=1))
