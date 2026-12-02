"""The deprecated --mini-ork run-dir scraper: never imitated, always reported."""

from __future__ import annotations

import json

from traceotter.pipeline import ingest


def test_scraped_run_files_are_never_imitated_and_are_reported(tmp_path):
    run = tmp_path / "runs" / "run-1"
    run.mkdir(parents=True)
    (run / "COMPLETION_REPORT.md").write_text("Status: APPROVE. All checks completed.")
    result = ingest([tmp_path / "runs"], tmp_path / "out")
    [episode] = result["episodes"]
    assert episode.labels.should_imitate is False  # "APPROVE" in a file is not evidence
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["legacyMiniOrkArtifacts"] == 1
    assert "--mini-ork-export" in manifest["warnings"][0]


def test_session_files_raise_no_legacy_warning(tmp_path):
    (tmp_path / "s.jsonl").write_text(json.dumps({"cwd": "/w", "message": {"role": "user", "content": "task"}}))
    result = ingest([tmp_path / "s.jsonl"], tmp_path / "out")
    assert result["warnings"] == []
