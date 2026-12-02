"""The mini-ork.episodes/v1 adapter: labels come from mini-ork's evidence."""

from __future__ import annotations

import json

from traceotter.adapters import discover_files
from traceotter.cli import main
from traceotter.mini_ork_export import EXPORT_SCHEMA, is_mini_ork_export, parse_mini_ork_export
from traceotter.pipeline import ingest

GITHUB_TOKEN = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def _record(run_id, *, evidence, verdict, imitate, negative, verifier_verdict, text="done"):
    return {
        "schema": EXPORT_SCHEMA,
        "run_id": run_id,
        "recipe": "framework-edit",
        "task_class": "framework_edit",
        "status": "published",
        "verdict": "APPROVE",
        "created_at": "2026-12-01T10:00:00Z",
        "ended_at": "2026-12-01T10:20:00Z",
        "goal": "Fix the parser so empty input is rejected",
        "success_criteria": [],
        "target_repo": "app",
        "run_verdict": {"verdict": verdict, "levels": {}, "levels_ok": verdict == "pass"},
        "evidence": evidence,
        "verifiers": [{"name": "test", "verdict": verifier_verdict, "confidence": None}],
        "cost_usd": 0.12,
        "input_tokens": 900,
        "output_tokens": 300,
        "nodes": [{
            "node_id": "implementer", "node_type": "implementer", "lane": "minimax",
            "status": "success", "reward_g": 1.0, "reward_source": "artifact@v1", "process_reward": 0.6,
            "transcript": [
                {"role": "user", "blocks": [{"type": "text", "text": "Recipe prompt: fix the parser"}]},
                {"role": "assistant", "blocks": [
                    {"type": "tool_use", "name": "Write", "input": {"file_path": "src/parser.py"}},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q"}}]},
                {"role": "user", "blocks": [
                    {"type": "tool_result", "tool_use_id": "t", "is_error": False, "text": "3 passed"}]},
                {"role": "assistant", "blocks": [{"type": "text", "text": text}]},
            ],
        }],
        "diff": "--- a/src/parser.py\n+++ b/src/parser.py\n@@\n-x\n+y\n",
        "label": {"imitate": imitate, "negative": negative, "reason": ""},
    }


def _write_export(path, *records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_a_backed_passing_run_becomes_an_imitable_completed_episode(tmp_path):
    export = _write_export(tmp_path / "episodes.jsonl", _record(
        "run-a", evidence="backed", verdict="pass", imitate=True, negative=False, verifier_verdict="pass"))
    [episode] = parse_mini_ork_export(export)
    assert episode.source == "mini_ork_run"
    assert episode.labels.should_imitate is True
    assert episode.outcome.status == "completed"
    assert episode.outcome.tests_passed is True
    assert episode.outcome.cost_usd == 0.12
    assert episode.outcome.files_written == ["src/parser.py"]
    assert episode.task_type == "implementation"
    assert episode.labels.process_score == 0.6
    assert [s.action_kind for s in episode.steps] == ["message", "edit", "test", "final"]


def test_a_contradicted_run_is_a_failed_negative_episode(tmp_path):
    export = _write_export(tmp_path / "episodes.jsonl", _record(
        "run-b", evidence="contradicted", verdict="fail", imitate=False, negative=True,
        verifier_verdict="fail"))
    [episode] = parse_mini_ork_export(export)
    assert episode.labels.should_imitate is False
    assert episode.outcome.status == "failed"
    assert episode.outcome.tests_passed is False
    assert episode.labels.failure_modes == ["evidence_contradicted"]


def test_episode_ids_depend_on_the_run_not_the_file(tmp_path):
    record = _record("run-c", evidence="backed", verdict="pass", imitate=True, negative=False,
                     verifier_verdict="pass")
    [one] = parse_mini_ork_export(_write_export(tmp_path / "a.jsonl", record))
    [two] = parse_mini_ork_export(_write_export(tmp_path / "b.jsonl", record))
    assert one.episode_id == two.episode_id


def test_only_v1_exports_are_detected(tmp_path):
    export = _write_export(tmp_path / "x.jsonl", _record(
        "run-d", evidence="backed", verdict="pass", imitate=True, negative=False, verifier_verdict="pass"))
    session = tmp_path / "session.jsonl"
    session.write_text(json.dumps({"message": {"role": "user", "content": "hi"}}) + "\n")
    assert is_mini_ork_export(export)
    assert not is_mini_ork_export(session)


def test_ingest_expands_an_export_and_redacts_it(tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    _write_export(history / "episodes.jsonl",
                  _record("run-e", evidence="backed", verdict="pass", imitate=True, negative=False,
                          verifier_verdict="pass", text=f"token {GITHUB_TOKEN}"),
                  _record("run-f", evidence="contradicted", verdict="fail", imitate=False, negative=True,
                          verifier_verdict="fail"))
    result = ingest([history], tmp_path / "out")
    assert len(result["episodes"]) == 2
    written = (tmp_path / "out" / "episodes.jsonl").read_text()
    assert GITHUB_TOKEN not in written


def test_discovery_skips_copied_repos_inside_run_dirs(tmp_path):
    run = tmp_path / "runs" / "r1"
    (run / "verifier-test-work" / "repo").mkdir(parents=True)
    (run / "verifier-test-work" / "repo" / "summary.json").write_text("{}")
    (run / "node_modules" / "pkg").mkdir(parents=True)
    (run / "node_modules" / "pkg" / "x.jsonl").write_text("{}\n")
    (run / "run-verdict.json").write_text("{}")
    assert discover_files([tmp_path / "runs"]) == [run / "run-verdict.json"]


def test_cli_accepts_a_mini_ork_export(tmp_path, capsys, monkeypatch):
    export = _write_export(tmp_path / "episodes.jsonl", _record(
        "run-g", evidence="backed", verdict="pass", imitate=True, negative=False, verifier_verdict="pass"))
    monkeypatch.setattr("sys.argv", ["traceotter", "--json", "ingest", "--mini-ork-export", str(export),
                                     "--out", str(tmp_path / "out")])
    rc = main()
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["episodes"] == 1
