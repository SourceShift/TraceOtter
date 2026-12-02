"""A mini-ork node's own agent session is not ingested a second time."""

from __future__ import annotations

import json

from traceotter.mini_ork_export import EXPORT_SCHEMA
from traceotter.pipeline import ingest

SID = "e2994819-7d04-46e2-8579-c4831a4d5efa"


def _claude(path, text="fix it"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sessionId": path.stem, "cwd": "/w",
                                "message": {"role": "user", "content": text}}) + "\n")


def _export(path, session_id):
    record = {"schema": EXPORT_SCHEMA, "run_id": "r1", "recipe": "code-fix", "task_class": "code_fix",
              "goal": "fix it", "label": {"imitate": True}, "run_verdict": {"verdict": "pass"},
              "nodes": [{"node_type": "implementer", "status": "success", "session_id": session_id,
                         "transcript": []}], "verifiers": [], "diff": ""}
    path.write_text(json.dumps(record) + "\n")


def test_sessions_an_export_holds_are_skipped(tmp_path):
    projects = tmp_path / "projects" / "-wt"
    _claude(projects / f"{SID}.jsonl")
    _claude(projects / SID / "subagents" / "agent-a1.jsonl", "search the repo")
    _claude(projects / "11111111-2222-3333-4444-555555555555.jsonl", "my own task")
    _export(tmp_path / "export.jsonl", SID)
    result = ingest([tmp_path / "export.jsonl", tmp_path / "projects"], tmp_path / "out")
    assert sorted(e.source for e in result["episodes"]) == ["claude_jsonl", "mini_ork_run"]
    assert result["duplicate_sessions"] == 2
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["duplicateMiniOrkSessions"] == 2


def test_without_an_export_every_session_is_kept(tmp_path):
    _claude(tmp_path / "projects" / f"{SID}.jsonl")
    assert len(ingest([tmp_path / "projects"], tmp_path / "out")["episodes"]) == 1
