"""Episode ids name a session, not the path it was read through."""

from __future__ import annotations

import json

from traceotter.adapters import parse_file


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def _claude(session, text="fix it"):
    return [{"sessionId": session, "cwd": "/w", "message": {"role": "user", "content": text}}]


def test_a_symlinked_path_gives_the_same_id(tmp_path):
    real = _write(tmp_path / "volume" / "proj" / "abc.jsonl", [{"cwd": "/w", "message": {"role": "user", "content": "t"}}])
    (tmp_path / "home").symlink_to(tmp_path / "volume")
    assert parse_file(tmp_path / "home" / "proj" / "abc.jsonl").episode_id == parse_file(real).episode_id


def test_a_copied_session_keeps_its_id(tmp_path):
    rows = _claude("s-1")
    a = _write(tmp_path / "laptop" / "s-1.jsonl", rows)
    b = _write(tmp_path / "backup" / "s-1.jsonl", rows)
    assert parse_file(a).episode_id == parse_file(b).episode_id


def test_a_subagent_transcript_is_not_its_parent(tmp_path):
    parent = _write(tmp_path / "s-1.jsonl", _claude("s-1"))
    agent = _write(tmp_path / "s-1" / "subagents" / "agent-a1.jsonl", _claude("s-1", "search the repo"))
    assert parse_file(parent).episode_id != parse_file(agent).episode_id


def test_codex_sessions_key_on_the_session_meta_id(tmp_path):
    def rows(sid):
        return [{"type": "session_meta", "payload": {"id": sid, "cwd": "/w"}},
                {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                       "content": [{"type": "input_text", "text": "task"}]}}]
    a = _write(tmp_path / "a" / "rollout-1.jsonl", rows("x"))
    b = _write(tmp_path / "b" / "rollout-1.jsonl", rows("x"))
    c = _write(tmp_path / "c" / "rollout-1.jsonl", rows("y"))
    assert parse_file(a).episode_id == parse_file(b).episode_id != parse_file(c).episode_id
