"""JSONL helpers."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Iterable, Any


def state_dir() -> Path:
    """Home for outputs no caller named a path for: $TRACEOTTER_STATE_DIR, else ~/.traceotter."""
    return Path(os.environ.get("TRACEOTTER_STATE_DIR") or Path.home() / ".traceotter").expanduser()


def code_commit(short: bool = False) -> str | None:
    """The TraceOtter checkout's HEAD, or None without git or a checkout."""
    args = ["git", "rev-parse", *(["--short"] if short else []), "HEAD"]
    try:
        completed = subprocess.run(args, capture_output=True, text=True, cwd=Path(__file__).resolve().parent)
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows

