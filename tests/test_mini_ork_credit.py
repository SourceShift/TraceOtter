"""Data mini-ork labelled says so wherever it goes: report, dataset card, doctor."""

from __future__ import annotations

import json
import subprocess
import sys

from traceotter.mini_ork_export import EXPORT_SCHEMA, MINI_ORK_URL
from traceotter.pipeline import run_pipeline


def _record(run_id):
    return {"schema": EXPORT_SCHEMA, "run_id": run_id, "recipe": "code-fix", "task_class": "code_fix",
            "goal": f"fix bug {run_id}", "label": {"imitate": True}, "run_verdict": {"verdict": "pass"},
            "evidence": "backed", "verifiers": [{"name": "test", "verdict": "pass"}],
            "nodes": [{"node_type": "implementer", "status": "success", "transcript": []},
                      {"node_type": "verifier", "status": "success", "transcript": []}],
            "diff": "--- a/x.py\n+++ b/x.py\n"}


def test_the_report_and_dataset_card_credit_mini_ork(tmp_path):
    export = tmp_path / "episodes.jsonl"
    export.write_text("".join(json.dumps(_record(f"r{i}")) + "\n" for i in range(2)))
    (tmp_path / "episodes.jsonl.manifest.json").write_text(json.dumps(
        {"producer": {"name": "mini-ork", "version": "0.11.0", "url": MINI_ORK_URL}}))
    report = run_pipeline([export], tmp_path / "out")
    [credit] = report["labelledBy"]
    assert credit == {"name": "mini-ork", "version": "0.11.0", "url": MINI_ORK_URL, "runs": 2, "verifiedRuns": 2}
    assert report["sources"]["mini_ork_run"] == {"episodes": 2, "shouldImitate": 2}
    card = (tmp_path / "out" / "llamafactory" / "README.md").read_text()
    assert f"[mini-ork]({MINI_ORK_URL})" in card and "| mini_ork_run | 2 |" in card


def test_a_dataset_without_mini_ork_runs_names_no_producer(tmp_path):
    (tmp_path / "s.jsonl").write_text(json.dumps({"cwd": "/w", "message": {"role": "user", "content": "t"}}))
    report = run_pipeline([tmp_path / "s.jsonl"], tmp_path / "out")
    assert report["labelledBy"] == []
    assert "mini-ork" not in (tmp_path / "out" / "llamafactory" / "README.md").read_text()


def test_doctor_points_at_the_mini_ork_export():
    out = subprocess.run([sys.executable, "-m", "traceotter.cli", "--json", "doctor"],
                         capture_output=True, text=True, check=True).stdout
    payload = json.loads(out)
    assert "mini_ork_export" in payload["adapters"]
    assert payload["miniOrk"]["url"] == MINI_ORK_URL
