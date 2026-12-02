"""Ingest caps keep a session's ending and every source's share of files."""

from __future__ import annotations

import json

from traceotter.adapters import load_jsonl, parse_file
from traceotter.pipeline import ingest


def test_a_capped_read_keeps_the_head_and_the_tail(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps({"i": i}) for i in range(10)))
    assert [r["i"] for r in load_jsonl(path, 4)] == [0, 1, 8, 9]
    assert [r["i"] for r in load_jsonl(path)] == list(range(10))


def test_a_capped_session_still_reaches_its_final_test_result(tmp_path):
    rows = [{"cwd": "/w", "message": {"role": "user", "content": "fix it"}}]
    rows += [{"cwd": "/w", "message": {"role": "assistant", "content": f"thinking {i}"}} for i in range(40)]
    rows += [
        {"cwd": "/w", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "pytest -q"}}]}},
        {"cwd": "/w", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t", "content": "3 passed", "is_error": False}]}},
        {"cwd": "/w", "message": {"role": "assistant", "content": "final: done"}},
    ]
    path = tmp_path / "long.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    episode = parse_file(path, max_events=10)
    assert episode.outcome.tests_passed is True
    assert any(s.action_kind == "final" for s in episode.steps)


def _session(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cwd": "/w", "message": {"role": "user", "content": "task"}}) + "\n")


def test_the_file_limit_applies_per_source_root(tmp_path):
    for i in range(5):
        _session(tmp_path / "claude" / f"c{i}.jsonl")
    for i in range(2):
        _session(tmp_path / "codex" / f"rollout-{i}.jsonl")
    result = ingest([tmp_path / "claude", tmp_path / "codex"], tmp_path / "out", limit_files=2)
    sources = [e.source_path for e in result["episodes"]]
    assert sum("rollout-" in s for s in sources) == 2
    assert result["files"] == 4
