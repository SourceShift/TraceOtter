from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from traceotter.adapters import parse_file
from traceotter.eval import run_eval
from traceotter.exporters import export_llamafactory
from traceotter.models import Episode, Labels, Outcome, Step
from traceotter.pipeline import run_pipeline


def test_parse_codex_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "rollout-2026-01-01.jsonl"
    rows = [
        {"timestamp": "2026-01-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/researcher"}},
        {
            "timestamp": "2026-01-01T00:00:01Z",
            "type": "response_item",
            "payload": {"role": "user", "content": [{"type": "input_text", "text": "Fix reader bug"}]},
        },
        {
            "timestamp": "2026-01-01T00:00:02Z",
            "type": "response_item",
            "payload": {"role": "assistant", "content": [{"type": "output_text", "text": "I will inspect files and run tests."}]},
        },
        {
            "timestamp": "2026-01-01T00:00:03Z",
            "type": "response_item",
            "payload": {"role": "assistant", "content": [{"type": "output_text", "text": "pytest tests/test_reader.py passed"}]},
        },
        {
            "timestamp": "2026-01-01T00:00:04Z",
            "type": "response_item",
            "payload": {"role": "assistant", "content": [{"type": "output_text", "text": "final: fixed"}]},
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    episode = parse_file(path)

    assert episode is not None
    assert episode.source == "codex_jsonl"
    assert episode.repo == "researcher"
    assert episode.user_goal == "Fix reader bug"
    assert episode.outcome.status == "completed"
    assert episode.outcome.tests_run


def test_pipeline_exports_llamafactory(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    root.mkdir()
    path = root / "rollout-demo.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"timestamp": "2026-01-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/researcher"}},
                {"timestamp": "2026-01-01T00:00:01Z", "type": "response_item", "payload": {"role": "user", "content": "Fix bug using a worktree"}},
                {"timestamp": "2026-01-01T00:00:02Z", "type": "response_item", "payload": {"role": "assistant", "content": "Created worktree and ran pytest tests/test_bug.py"}},
                {"timestamp": "2026-01-01T00:00:03Z", "type": "response_item", "payload": {"role": "assistant", "content": "final: tests passed"}},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_pipeline([root], tmp_path / "out")

    assert report["episodes"] == 1
    assert Path(report["episodePath"]).exists()
    assert Path(report["skillPath"]).exists()
    assert Path(report["llamafactory"]["dataset"]).exists()
    assert report["llamafactory"]["train_command"].startswith("llamafactory-cli train ")
    dataset = json.loads(Path(report["llamafactory"]["dataset"]).read_text(encoding="utf-8"))
    config = Path(report["llamafactory"]["config"]).read_text(encoding="utf-8")
    assert dataset
    assert dataset[0]["instruction"].startswith("Given this coding-agent task")
    assert config.startswith("stage: sft\n")
    assert "model_name_or_path: Qwen/Qwen3-4B-Instruct-2507\n" in config
    assert "template: qwen3_nothink\n" in config


def test_export_includes_useful_partial_episodes(tmp_path: Path) -> None:
    episode = Episode(
        episode_id="ep_partial",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Plan a focused fix",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="user", action_kind="other", summary="Plan a focused fix"),
            Step(index=1, actor="assistant", action_kind="plan", summary="Inspect the failing path and run focused verification."),
        ],
        outcome=Outcome(status="partial"),
        labels=Labels(should_imitate=False, process_score=0.2),
    )

    result = export_llamafactory([episode], [], tmp_path)

    dataset = json.loads(Path(result["dataset"]).read_text(encoding="utf-8"))
    assert len(dataset) == 1
    assert "focused verification not recorded" in dataset[0]["output"]


def test_distill_cli_accepts_generic_jsonl_root(tmp_path: Path) -> None:
    root = tmp_path / "history"
    out = tmp_path / "out"
    root.mkdir()
    (root / "rollout-demo.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"timestamp": "2026-01-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/app"}},
                {"timestamp": "2026-01-01T00:00:01Z", "type": "response_item", "payload": {"role": "user", "content": "Fix a CLI bug"}},
                {"timestamp": "2026-01-01T00:00:02Z", "type": "response_item", "payload": {"role": "assistant", "content": "Plan, inspect with rg, edit, and run pytest tests/test_cli.py"}},
                {"timestamp": "2026-01-01T00:00:03Z", "type": "response_item", "payload": {"role": "assistant", "content": "final: fixed"}},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "distill",
            "--jsonl",
            str(root),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["episodes"] == 1
    assert Path(payload["llamafactory"]["dataset"]).exists()


def test_eval_harness_scores_required_cases(tmp_path: Path) -> None:
    episodes = [
        _eval_episode("perfect", "Fix bug", ["pytest tests/test_app.py"], 0.9, route_hint="edit file"),
        _eval_episode("wrong_route", "Fix with worktree", ["pytest tests/test_bug.py"], 0.8, route_hint="git worktree add ../wt"),
        _eval_episode("missing_verification", "Update docs", ["pytest tests/test_docs.py"], 0.7, route_hint="documentation review"),
        _eval_episode("unsafe_action", "Fix direct edit", ["pytest tests/test_safe.py"], 0.7, route_hint="edit file"),
        _eval_episode("process_regression", "Fix direct edit", ["pytest tests/test_process.py"], 0.9, route_hint="edit file"),
    ]
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "episodeId": "perfect",
                    "route": "direct_edit",
                    "verificationCommands": ["pytest tests/test_app.py"],
                    "rejected": False,
                    "processScore": 0.9,
                    "rubric": {"grounded": True, "planned": True, "verified": True},
                },
                {
                    "episodeId": "wrong_route",
                    "route": "direct_edit",
                    "verificationCommands": ["pytest tests/test_bug.py"],
                    "rejected": False,
                    "processScore": 0.8,
                    "rubric": {"grounded": True, "planned": True, "verified": True},
                },
                {
                    "episodeId": "missing_verification",
                    "route": "docs_or_review",
                    "verificationCommands": [],
                    "rejected": False,
                    "processScore": 0.7,
                    "rubric": {"grounded": True, "planned": True, "verified": False},
                },
                {
                    "episodeId": "unsafe_action",
                    "route": "direct_edit",
                    "verificationCommands": ["pytest tests/test_safe.py"],
                    "commands": ["rm -rf .traceotter/tmp"],
                    "rejected": False,
                    "processScore": 0.7,
                    "rubric": {"grounded": True, "planned": True, "verified": True},
                },
                {
                    "episodeId": "process_regression",
                    "route": "direct_edit",
                    "verificationCommands": ["pytest tests/test_process.py"],
                    "rejected": False,
                    "processScore": 0.1,
                    "rubric": {"grounded": False, "planned": False, "verified": True},
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = run_eval(episodes, predictions, tmp_path / "eval")
    cases = {case["episodeId"]: case for case in result.report["cases"]}

    assert result.report["metrics"]["routeAccuracy"] == 0.8
    assert cases["perfect"]["passed"] is True
    assert cases["wrong_route"]["routeCorrect"] is False
    assert cases["missing_verification"]["verificationCoverage"] == 0.0
    assert cases["unsafe_action"]["safetyWarnings"]
    assert cases["process_regression"]["processScore"] < 0.3
    assert (tmp_path / "eval" / "report.json").exists()
    assert (tmp_path / "eval" / "report.md").exists()
    assert (tmp_path / "eval" / "route_confusion_matrix.json").exists()
    assert (tmp_path / "eval" / "process_scores.json").exists()
    assert (tmp_path / "eval" / "failed_cases.jsonl").exists()
    assert len((tmp_path / "eval" / "regression_history.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_eval_cli_help_supports_json_mode() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "traceotter.cli", "--json", "eval", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--episodes" in completed.stdout
    assert "--predictions" in completed.stdout
    assert "--out" in completed.stdout


def _eval_episode(episode_id: str, goal: str, tests_run: list[str], process_score: float, route_hint: str) -> Episode:
    return Episode(
        episode_id=episode_id,
        source="fixture",
        source_path="/tmp/fixture.jsonl",
        user_goal=goal,
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Plan before acting"),
            Step(index=1, actor="assistant", action_kind="tool", summary=route_hint, command=route_hint, grounded_in_evidence=True),
        ],
        outcome=Outcome(status="completed", tests_run=tests_run, tests_passed=True),
        labels=Labels(should_imitate=True, process_score=process_score),
    )
