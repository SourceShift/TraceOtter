from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from traceotter.adapters import parse_file
from traceotter.eval import _expected_route, run_eval
from traceotter.exporters import (
    _episode_target,
    _should_export_for_sft,
    _target_procedure,
    _target_route,
    _target_verification,
    export_llamafactory,
)
from traceotter.io import read_jsonl, write_jsonl
from traceotter.llm import polish_target
from traceotter.models import Episode, Labels, Outcome, Step
from traceotter.mix import run_mix
from traceotter.onpolicy import export_onpolicy
from traceotter.pipeline import run_pipeline
from traceotter.quality import run_quality
from traceotter.reward import export_reward
from traceotter.skills import consolidate_skills
from traceotter.targets import export_targets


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
    assert "verification not recorded" in dataset[0]["output"]


def test_target_route_delegates_to_expected_route_canonical() -> None:
    episode = Episode(
        episode_id="ep_route_worktree",
        source="fixture",
        source_path="/tmp/rollout.jsonl",
        user_goal="Open a worktree to isolate the fix",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="edit", summary="git worktree add ../wt -b fix", command="git worktree add ../wt -b fix"),
        ],
        outcome=Outcome(status="completed", tests_run=["pytest tests/test_wt.py"], tests_passed=True),
        labels=Labels(should_imitate=True, process_score=0.8),
    )
    assert _target_route(episode) == _expected_route(episode) == "worktree"

    docs_episode = Episode(
        episode_id="ep_route_docs",
        source="fixture",
        source_path="/tmp/rollout.jsonl",
        user_goal="Write documentation for the new module",
        task_type="docs",
        scope="single_file",
        # grounded route = ACTIONS taken: a genuine review reads, it does not edit
        # (the old fixture edited README yet claimed "docs_or_review" — the exact
        # keyword-vs-action mismatch the grounded label fixes).
        steps=[
            Step(index=0, actor="assistant", action_kind="read", summary="read the module and README", command="cat README.md"),
        ],
        outcome=Outcome(status="completed", tests_run=["pytest tests/test_docs.py"], tests_passed=True),
        labels=Labels(should_imitate=True, process_score=0.8),
    )
    assert _target_route(docs_episode) == _expected_route(docs_episode) == "docs_or_review"

    edit_episode = Episode(
        episode_id="ep_route_edit",
        source="fixture",
        source_path="/tmp/rollout.jsonl",
        user_goal="Patch the parser",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="edit", summary="patch parser", command="edit parser.py"),
        ],
        outcome=Outcome(status="completed", tests_run=["pytest tests/test_parser.py"], tests_passed=True),
        labels=Labels(should_imitate=True, process_score=0.8),
    )
    assert _target_route(edit_episode) == _expected_route(edit_episode) == "direct_edit"


def test_target_procedure_synthesizes_grounded_steps_from_partial_episode() -> None:
    episode = Episode(
        episode_id="ep_proc_partial",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Investigate checkout bug",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Read failing test path and trace inputs.", grounded_in_evidence=True),
            Step(index=1, actor="assistant", action_kind="search", summary="rg over checkout module", command="rg -n 'def total' checkout.py", grounded_in_evidence=True),
            Step(index=2, actor="assistant", action_kind="edit", summary="Patch the rounding branch", command="edit checkout.py", grounded_in_evidence=True),
            Step(index=3, actor="assistant", action_kind="test", summary="Run focused pytest", command="pytest tests/test_checkout.py -q", grounded_in_evidence=True),
        ],
        outcome=Outcome(status="partial"),
        labels=Labels(should_imitate=False, process_score=0.3),
    )

    procedure = _target_procedure(episode)

    assert "plan: Read failing test path" in procedure
    assert "search:" in procedure
    assert "edit:" in procedure
    assert "test:" in procedure
    assert "no grounded procedure" not in procedure
    assert "no reusable skill" not in procedure
    assert _target_route(episode) == "direct_edit"


def test_target_procedure_excludes_ungrounded_and_noisy_steps() -> None:
    episode = Episode(
        episode_id="ep_proc_filter",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Patch the cache",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Plan a small change", grounded_in_evidence=True),
            Step(index=1, actor="assistant", action_kind="other", summary="I'll think about this for a moment", noisy=True),
            Step(index=2, actor="assistant", action_kind="edit", summary="Drop the stray comment", grounded_in_evidence=False),
            Step(index=3, actor="assistant", action_kind="edit", summary="Patch the cache eviction", command="edit cache.py", grounded_in_evidence=True),
            Step(index=4, actor="assistant", action_kind="test", summary="Run the focused test", command="pytest tests/test_cache.py", grounded_in_evidence=True),
        ],
        outcome=Outcome(status="partial"),
        labels=Labels(should_imitate=False, process_score=0.3),
    )

    procedure = _target_procedure(episode)

    assert "noisy" not in procedure.lower()
    assert "I'll think about this" not in procedure
    assert "Drop the stray comment" not in procedure
    assert "Patch the cache eviction" in procedure
    assert "pytest tests/test_cache.py" in procedure


def test_target_procedure_drops_redundant_loop_steps() -> None:
    loop_step = Step(index=2, actor="assistant", action_kind="test", summary="retry the build", command="pytest tests/test_x.py", grounded_in_evidence=True)
    episode = Episode(
        episode_id="ep_proc_loop",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Fix flaky test",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Trace the flake and form a hypothesis", grounded_in_evidence=True),
            Step(index=1, actor="assistant", action_kind="edit", summary="Stabilize fixture", command="edit tests/conftest.py", grounded_in_evidence=True),
            loop_step,
            loop_step,
            loop_step,
        ],
        outcome=Outcome(status="partial"),
        labels=Labels(should_imitate=False, process_score=0.2, failure_modes=["redundant_loop"]),
    )

    procedure = _target_procedure(episode)
    lines = [line for line in procedure.splitlines() if line.strip()]

    assert "Trace the flake" in procedure
    assert "Stabilize fixture" in procedure
    assert "retry the build" not in procedure
    assert "pytest tests/test_x.py" not in procedure


def test_target_procedure_dedupes_consecutive_summaries() -> None:
    episode = Episode(
        episode_id="ep_proc_dup",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Tighten the parser loop",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Identify the duplicate-pass cost", grounded_in_evidence=True),
            Step(index=1, actor="assistant", action_kind="edit", summary="Cache the parse result", command="edit parser.py", grounded_in_evidence=True),
            Step(index=2, actor="assistant", action_kind="edit", summary="Cache the parse result", command="edit parser.py", grounded_in_evidence=True),
            Step(index=3, actor="assistant", action_kind="test", summary="Run the focused test", command="pytest tests/test_parser.py", grounded_in_evidence=True),
        ],
        outcome=Outcome(status="partial"),
        labels=Labels(should_imitate=False, process_score=0.3),
    )

    procedure = _target_procedure(episode)
    occurrences = procedure.count("Cache the parse result")

    assert occurrences == 1


def test_target_verification_uses_recorded_and_detected_commands() -> None:
    episode = Episode(
        episode_id="ep_verif_recorded",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Patch the checkout",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Read failing test path", grounded_in_evidence=True),
            Step(index=1, actor="assistant", action_kind="test", summary="Run focused pytest", command="pytest tests/test_checkout.py -q", grounded_in_evidence=True),
            Step(index=2, actor="assistant", action_kind="edit", summary="Patch the rounding", command="edit checkout.py", grounded_in_evidence=True),
        ],
        outcome=Outcome(status="completed", tests_run=["pytest tests/test_checkout.py -q"], tests_passed=True),
        labels=Labels(should_imitate=True, process_score=0.8),
    )

    verification = _target_verification(episode)

    assert "pytest tests/test_checkout.py -q" in verification
    assert "verification not recorded" not in verification

    step_only = Episode(
        episode_id="ep_verif_step_only",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Patch the parser",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="test", summary="Run focused pytest", command="pytest tests/test_parser.py -q", grounded_in_evidence=True),
        ],
        outcome=Outcome(status="partial"),
        labels=Labels(should_imitate=False, process_score=0.3),
    )

    assert "pytest tests/test_parser.py -q" in _target_verification(step_only)
    assert _target_verification(
        Episode(
            episode_id="ep_verif_empty",
            source="fixture",
            source_path="/tmp/rollout.jsonl",
            user_goal="no verification",
            steps=[Step(index=0, actor="assistant", action_kind="plan", summary="plan", grounded_in_evidence=True)],
            outcome=Outcome(status="partial"),
            labels=Labels(should_imitate=False, process_score=0.1),
        )
    ) == "- verification not recorded"


def test_episode_target_keeps_thin_partial_episode_grounded() -> None:
    """Regression: a partial episode must yield a non-empty grounded target, not 'no reusable skill'."""
    episode = Episode(
        episode_id="ep_thin_partial",
        source="codex_jsonl",
        source_path="/tmp/rollout.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal="Investigate the test flake",
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Re-read the failing path and form a hypothesis.", grounded_in_evidence=True),
            Step(index=1, actor="assistant", action_kind="search", summary="rg the failing symbol", command="rg -n 'parse_row' parser.py", grounded_in_evidence=True),
        ],
        outcome=Outcome(status="partial"),
        labels=Labels(should_imitate=False, process_score=0.25, useful_skill_candidates=["focused verification"]),
    )

    output = _episode_target(episode)

    assert "no reusable skill" not in output
    assert "Re-read the failing path" in output
    assert "rg the failing symbol" in output
    assert "verification not recorded" in output
    assert output.startswith("route: docs_or_review\nprocedure:")  # grounded: searched, never edited


def test_quality_reports_and_filters_unsafe_episodes(tmp_path: Path) -> None:
    episodes = [
        _quality_episode("safe", "Fix a bug", tests_run=["pytest tests/test_app.py"]),
        _quality_episode("secret", "Rotate leaked token sk-1234567890abcdef1234567890abcdef", tests_run=["pytest tests/test_app.py"]),
        _quality_episode("duplicate_a", "Refactor parser", tests_run=["pytest tests/test_parser.py"]),
        _quality_episode("duplicate_b", "Refactor parser", tests_run=["pytest tests/test_parser.py"]),
        _quality_episode("failed_imitable", "Fix failing worker", status="failed", should_imitate=True, tests_run=["pytest tests/test_worker.py"]),
        _quality_episode("overlong", "Summarize huge trace " + "x" * 33_000, tests_run=["pytest tests/test_huge.py"]),
    ]
    path = tmp_path / "episodes.jsonl"
    write_jsonl(path, (episode.to_dict() for episode in episodes))

    report = run_quality(path, tmp_path / "quality")

    warning_counts = report["warningCounts"]
    assert warning_counts["secret"] == 1
    assert warning_counts["duplicate"] == 1
    assert warning_counts["failed_trace"] == 1
    assert warning_counts["overlong"] == 1
    assert report["sourceCounts"]["fixture"] == 6
    assert report["taskTypeCounts"]["bug_fix"] == 6
    assert report["statusCounts"]["completed"] == 5
    filtered = read_jsonl(Path(report["artifacts"]["filteredEpisodes"]))
    assert [row["episodeId"] for row in filtered] == ["safe", "duplicate_a"]
    assert Path(report["artifacts"]["report"]).exists()
    assert Path(report["artifacts"]["markdown"]).exists()
    assert Path(report["artifacts"]["warnings"]).exists()


def test_quality_flags_empty_noisy_missing_verification_and_adp(tmp_path: Path) -> None:
    rows = [
        _quality_episode("empty_goal", "", tests_run=["pytest tests/test_goal.py"]).to_dict(),
        _quality_episode("noisy", "Inspect logs", noisy=True, task_type="analysis", tests_run=["pytest tests/test_logs.py"]).to_dict(),
        _quality_episode("missing_verification", "Fix without tests", tests_run=[]).to_dict(),
        {
            "episodeId": "bad_adp",
            "source": "fixture",
            "sourcePath": "fixture.jsonl",
            "userGoal": "Bad schema",
            "steps": [{"index": 0, "actor": "assistant", "summary": "Missing action kind"}],
            "outcome": {"status": "completed", "testsRun": ["pytest tests/test_schema.py"]},
        },
    ]
    path = tmp_path / "episodes.jsonl"
    write_jsonl(path, rows)

    report = run_quality(path, tmp_path / "quality", adp_validate=True)

    warning_counts = report["warningCounts"]
    assert warning_counts["empty_goal"] == 1
    assert warning_counts["noisy_only"] == 1
    assert warning_counts["missing_verification"] == 1
    assert warning_counts["adp_schema"] >= 1
    warnings = read_jsonl(Path(report["artifacts"]["warnings"]))
    assert any(row["episodeId"] == "bad_adp" and row["type"] == "adp_schema" for row in warnings)


def test_quality_cli_fail_on_returns_nonzero(tmp_path: Path) -> None:
    path = tmp_path / "episodes.jsonl"
    write_jsonl(path, [_quality_episode("secret", "Fix token secret=1234567890abcdef", tests_run=["pytest tests/test_secret.py"]).to_dict()])

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "quality",
            "--episodes",
            str(path),
            "--out",
            str(tmp_path / "quality"),
            "--fail-on",
            "secret,duplicate",
        ],
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert payload["failingWarningTypes"] == ["secret"]


def test_filtered_episodes_export_to_llamafactory(tmp_path: Path) -> None:
    path = tmp_path / "episodes.jsonl"
    write_jsonl(
        path,
        [
            _quality_episode("safe", "Fix safe bug", tests_run=["pytest tests/test_safe.py"]).to_dict(),
            _quality_episode("empty_goal", "", tests_run=["pytest tests/test_empty.py"]).to_dict(),
        ],
    )
    report = run_quality(path, tmp_path / "quality")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "export-llamafactory",
            "--episodes",
            report["artifacts"]["filteredEpisodes"],
            "--out",
            str(tmp_path / "llamafactory"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    dataset = json.loads(Path(payload["dataset"]).read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert len(dataset) == 1
    assert "Fix safe bug" in dataset[0]["input"]


def test_export_targets_writes_all_target_types_with_metadata(tmp_path: Path) -> None:
    episodes = [
        _target_episode("good", "Fix parser", tests_run=["pytest tests/test_parser.py"]),
        _target_episode("failed", "Fix worker", status="failed", should_imitate=True, failure_modes=["test suite failed"]),
        _target_episode("partial", "Investigate bug", status="partial", should_imitate=False),
    ]

    result = export_targets(episodes, tmp_path / "targets")

    assert result["counts"] == {"route": 1, "tool": 1, "verification": 1, "recovery": 2, "review": 1}
    dataset_info = json.loads(Path(result["dataset_info"]).read_text(encoding="utf-8"))
    assert dataset_info["totalExamples"] == 6
    assert dataset_info["files"]["route"] == "route_sft.json"
    for target in ["route", "tool", "verification", "recovery", "review"]:
        rows = json.loads((tmp_path / "targets" / f"{target}_sft.json").read_text(encoding="utf-8"))
        assert rows
        assert rows[0]["target"] == target
        assert rows[0]["provenance"]["episodeId"]
        assert "processScore" in rows[0]["qualityLabels"]


def test_failed_traces_are_recovery_only_targets(tmp_path: Path) -> None:
    failed = _target_episode("failed", "Fix worker", status="failed", should_imitate=True, failure_modes=["command failed"])

    result = export_targets([failed], tmp_path / "targets")

    assert result["counts"] == {"route": 0, "tool": 0, "verification": 0, "recovery": 1, "review": 0}
    recovery = json.loads((tmp_path / "targets" / "recovery_sft.json").read_text(encoding="utf-8"))
    assert recovery[0]["expectedLabel"] == "negative"
    assert recovery[0]["qualityLabels"]["exampleKind"] == "recovery_negative"
    assert "command failed" in recovery[0]["expectedOutput"]


def test_export_targets_cli_writes_requested_targets_and_rejects_unknown(tmp_path: Path) -> None:
    episodes_path = tmp_path / "episodes.jsonl"
    write_jsonl(episodes_path, [_target_episode("good", "Fix CLI", tests_run=["pytest tests/test_cli.py"]).to_dict()])

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "export-targets",
            "--episodes",
            str(episodes_path),
            "--targets",
            "route,recovery",
            "--out",
            str(tmp_path / "targets"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["counts"] == {"route": 1, "recovery": 0}
    assert Path(payload["files"]["route"]).name == "route_sft.json"
    assert not (tmp_path / "targets" / "tool_sft.json").exists()

    rejected = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "export-targets",
            "--episodes",
            str(episodes_path),
            "--targets",
            "route,patch",
            "--out",
            str(tmp_path / "bad-targets"),
        ],
        capture_output=True,
        text=True,
    )
    rejected_payload = json.loads(rejected.stdout)
    assert rejected.returncode == 1
    assert rejected_payload["ok"] is False
    assert "Unknown target(s): patch" in rejected_payload["error"]


def test_consolidate_skills_scores_confidence_from_quality_evidence() -> None:
    episodes = [
        _target_episode("a", "Use focused verification", tests_run=["pytest tests/test_a.py"], process_score=0.9),
        _target_episode("b", "Use focused verification", tests_run=["pytest tests/test_b.py"], process_score=0.8),
        _target_episode("c", "Use focused verification", tests_run=["pytest tests/test_c.py"], process_score=0.85),
    ]
    for episode in episodes:
        episode.labels.useful_skill_candidates = ["focused verification"]

    skills = consolidate_skills(episodes, min_support=2)

    assert len(skills) == 1
    assert skills[0].status == "stable"
    assert skills[0].confidence >= 0.75
    assert skills[0].source_episode_ids == ["a", "b", "c"]
    assert any("support=3" in item and "tested=3" in item for item in skills[0].verification)


def test_mix_local_only_weights_export_and_preserves_unique_episode_file(tmp_path: Path) -> None:
    local = tmp_path / "local.jsonl"
    write_jsonl(local, [_quality_episode("local_one", "Fix local parser", tests_run=["pytest tests/test_parser.py"]).to_dict()])

    report = run_mix(local, [], [], 3.0, tmp_path / "mixed")

    episodes = read_jsonl(Path(report["episodePath"]))
    dataset = json.loads(Path(report["llamafactory"]["dataset"]).read_text(encoding="utf-8"))
    mix_report = json.loads((tmp_path / "mixed" / "mix_report.json").read_text(encoding="utf-8"))
    assert len(episodes) == 1
    assert len(dataset) == 3
    assert report["rawSourceCounts"] == {"local": 1}
    assert report["weightedSourceCounts"] == {"local": 3.0}
    assert report["exportSourceCounts"] == {"local": 3}
    assert mix_report["localWeight"] == 3.0
    assert all(row["provenance"]["source"] == "local" for row in dataset)
    assert Path(report["llamafactory"]["dataset"]).name == "traceotter_mixed_sft.json"
    assert (tmp_path / "mixed" / "llamafactory" / "dataset_info.json").exists()
    assert (tmp_path / "mixed" / "llamafactory" / "llamafactory_sft.yaml").exists()


def test_mix_normalizes_adp_and_open_swe_with_source_stats_and_provenance(tmp_path: Path) -> None:
    local = tmp_path / "local.jsonl"
    adp = tmp_path / "adp"
    open_swe = tmp_path / "open_swe.jsonl"
    adp.mkdir()
    write_jsonl(local, [_quality_episode("local_one", "Fix local bug", tests_run=["pytest tests/test_local.py"]).to_dict()])
    (adp / "records.json").write_text(
        json.dumps(
            [
                {
                    "id": "adp-one",
                    "user_goal": "Repair API handler",
                    "repo": "public/api",
                    "steps": [
                        {"role": "user", "content": "Repair API handler"},
                        {"role": "assistant", "summary": "Edit handler and run pytest tests/test_api.py", "command": "pytest tests/test_api.py"},
                    ],
                    "outcome": {"status": "completed", "tests_run": ["pytest tests/test_api.py"]},
                }
            ]
        ),
        encoding="utf-8",
    )
    open_swe.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "instance_id": "swe-one",
                    "problem_statement": "Fix CLI help",
                    "repository": "public/cli",
                    "trajectory": ["Inspect parser", "Patch help text", "Run pytest tests/test_cli.py"],
                    "tests": ["pytest tests/test_cli.py"],
                },
                {"instance_id": "bad", "trajectory": "not a list"},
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
            "mix",
            "--local",
            str(local),
            "--adp",
            str(adp),
            "--open-swe",
            str(open_swe),
            "--local-weight",
            "2",
            "--out",
            str(tmp_path / "mixed"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    episodes = read_jsonl(Path(payload["episodePath"]))
    dataset = json.loads(Path(payload["llamafactory"]["dataset"]).read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["rawSourceCounts"] == {"adp": 1, "local": 1, "open_swe": 1}
    assert payload["weightedSourceCounts"] == {"adp": 1.0, "local": 2.0, "open_swe": 1.0}
    assert len(payload["recordsSkipped"]) == 1
    assert {row["source"] for row in episodes} == {"local", "adp", "open_swe"}
    assert [row["provenance"]["source"] for row in dataset].count("local") == 2
    assert {row["provenance"]["source"] for row in dataset} == {"local", "adp", "open_swe"}
    assert "traceotter_mixed_sft" in json.loads((tmp_path / "mixed" / "llamafactory" / "dataset_info.json").read_text(encoding="utf-8"))


def test_mix_cli_rejects_non_positive_local_weight(tmp_path: Path) -> None:
    local = tmp_path / "local.jsonl"
    write_jsonl(local, [_quality_episode("local_one", "Fix local bug", tests_run=["pytest tests/test_local.py"]).to_dict()])

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "mix",
            "--local",
            str(local),
            "--local-weight",
            "0",
            "--out",
            str(tmp_path / "mixed"),
        ],
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert completed.returncode == 1
    assert payload["ok"] is False
    assert "--local-weight must be a positive numeric value" in payload["error"]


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

    assert result.report["metrics"]["routeAccuracy"] == 0.6  # grounded routes (was 0.8 under circular keyword label)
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


def test_curation_ab_recommends_exclude_when_filtering_improves_metrics(tmp_path: Path) -> None:
    from traceotter.curation import run_curation_ab, write_curation_ab_report

    episodes = [
        _eval_episode("a_keep", "Fix bug A", ["pytest tests/test_a.py"], 0.9, route_hint="edit file"),
        _eval_episode("b_keep", "Fix bug B", ["pytest tests/test_b.py"], 0.9, route_hint="edit file"),
        _eval_episode("c_empty", "", [], 0.9, route_hint="edit file"),
        _eval_episode("d_empty", "", [], 0.9, route_hint="edit file"),
    ]
    episodes_path = tmp_path / "episodes.jsonl"
    write_jsonl(episodes_path, (episode.to_dict() for episode in episodes))

    predictions_path = tmp_path / "predictions.jsonl"
    write_jsonl(
        predictions_path,
        [
            {
                "episodeId": "a_keep",
                "route": "direct_edit",
                "verificationCommands": ["pytest tests/test_a.py"],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": True},
            },
            {
                "episodeId": "b_keep",
                "route": "direct_edit",
                "verificationCommands": ["pytest tests/test_b.py"],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": True},
            },
            {
                "episodeId": "c_empty",
                "route": "worktree",
                "verificationCommands": [],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": False},
            },
            {
                "episodeId": "d_empty",
                "route": "worktree",
                "verificationCommands": [],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": False},
            },
        ],
    )

    report = run_curation_ab(episodes_path, predictions_path, tmp_path / "scratch", warning_types=["empty_goal"])

    empty = next(row for row in report["warnings"] if row["type"] == "empty_goal")
    assert report["ok"] is True
    assert empty["episodesDropped"] == 2
    assert empty["recommendation"] == "exclude"
    assert empty["metrics"]["with"]["routeAccuracy"] == 0.5
    assert empty["metrics"]["without"]["routeAccuracy"] == 1.0
    assert empty["delta"]["routeAccuracy"] == 0.5
    assert empty["delta"]["rubricScore"] == 0.0

    report_path = write_curation_ab_report(report, tmp_path / "out")
    assert report_path.name == "curation_ab.json"
    assert report_path.exists()
    assert (tmp_path / "out" / "curation_ab.md").exists()
    blob = json.loads(report_path.read_text(encoding="utf-8"))
    assert blob["warnings"][0]["recommendation"] == "exclude"


def test_curation_ab_recommends_keep_when_filtering_does_not_improve_metrics(tmp_path: Path) -> None:
    from traceotter.curation import run_curation_ab

    episodes = [
        _eval_episode("a_keep", "Fix bug A", ["pytest tests/test_a.py"], 0.9, route_hint="edit file"),
        _eval_episode("b_keep", "Fix bug B", ["pytest tests/test_b.py"], 0.9, route_hint="edit file"),
        _eval_episode("c_empty", "", [], 0.9, route_hint="edit file"),
        _eval_episode("d_empty", "", [], 0.9, route_hint="edit file"),
    ]
    episodes_path = tmp_path / "episodes.jsonl"
    write_jsonl(episodes_path, (episode.to_dict() for episode in episodes))

    predictions_path = tmp_path / "predictions.jsonl"
    write_jsonl(
        predictions_path,
        [
            {
                "episodeId": "a_keep",
                "route": "direct_edit",
                "verificationCommands": ["pytest tests/test_a.py"],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": True},
            },
            {
                "episodeId": "b_keep",
                "route": "direct_edit",
                "verificationCommands": ["pytest tests/test_b.py"],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": True},
            },
            {
                "episodeId": "c_empty",
                "route": "direct_edit",
                "verificationCommands": [],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": False},
            },
            {
                "episodeId": "d_empty",
                "route": "direct_edit",
                "verificationCommands": [],
                "rejected": False,
                "processScore": 0.9,
                "rubric": {"grounded": True, "planned": True, "verified": False},
            },
        ],
    )

    report = run_curation_ab(episodes_path, predictions_path, tmp_path / "scratch", warning_types=["empty_goal"])

    empty = next(row for row in report["warnings"] if row["type"] == "empty_goal")
    assert empty["episodesDropped"] == 2
    assert empty["recommendation"] == "keep"
    assert empty["metrics"]["with"]["routeAccuracy"] == 1.0
    assert empty["metrics"]["without"]["routeAccuracy"] == 1.0
    assert empty["delta"]["routeAccuracy"] == 0.0
    assert empty["delta"]["verificationCoverage"] == 0.0
    assert empty["delta"]["rubricScore"] == 0.0


def test_curation_ab_cli_help_supports_json_mode() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "traceotter.cli", "--json", "curation-ab", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--episodes" in completed.stdout
    assert "--predictions" in completed.stdout
    assert "--out" in completed.stdout
    assert "--warning" in completed.stdout


def test_curation_ab_cli_writes_report_and_json_payload(tmp_path: Path) -> None:
    episodes = [
        _eval_episode("a_keep", "Fix bug A", ["pytest tests/test_a.py"], 0.9, route_hint="edit file"),
        _eval_episode("b_keep", "Fix bug B", ["pytest tests/test_b.py"], 0.9, route_hint="edit file"),
        _eval_episode("c_empty", "", [], 0.9, route_hint="edit file"),
        _eval_episode("d_empty", "", [], 0.9, route_hint="edit file"),
    ]
    episodes_path = tmp_path / "episodes.jsonl"
    write_jsonl(episodes_path, (episode.to_dict() for episode in episodes))

    predictions_path = tmp_path / "predictions.jsonl"
    write_jsonl(
        predictions_path,
        [
            {"episodeId": "a_keep", "route": "direct_edit", "verificationCommands": ["pytest tests/test_a.py"], "rejected": False, "processScore": 0.9, "rubric": {"grounded": True, "planned": True, "verified": True}},
            {"episodeId": "b_keep", "route": "direct_edit", "verificationCommands": ["pytest tests/test_b.py"], "rejected": False, "processScore": 0.9, "rubric": {"grounded": True, "planned": True, "verified": True}},
            {"episodeId": "c_empty", "route": "worktree", "verificationCommands": [], "rejected": False, "processScore": 0.9, "rubric": {"grounded": True, "planned": True, "verified": False}},
            {"episodeId": "d_empty", "route": "worktree", "verificationCommands": [], "rejected": False, "processScore": 0.9, "rubric": {"grounded": True, "planned": True, "verified": False}},
        ],
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "curation-ab",
            "--episodes",
            str(episodes_path),
            "--predictions",
            str(predictions_path),
            "--out",
            str(tmp_path / "out"),
            "--warning",
            "empty_goal",
        ],
        check=True,
        capture_output=True,
        env=_subprocess_env(),
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["episodes"] == 4
    assert Path(payload["reportPath"]).exists()
    assert Path(payload["reportPath"]).name == "curation_ab.json"
    assert payload["warnings"][0]["type"] == "empty_goal"
    assert payload["warnings"][0]["recommendation"] == "exclude"


def test_curation_ab_cli_returns_error_when_filter_empties_set(tmp_path: Path) -> None:
    episodes = [
        _eval_episode("a_empty", "", [], 0.9, route_hint="edit file"),
        _eval_episode("b_empty", "", [], 0.9, route_hint="edit file"),
    ]
    episodes_path = tmp_path / "episodes.jsonl"
    write_jsonl(episodes_path, (episode.to_dict() for episode in episodes))

    predictions_path = tmp_path / "predictions.jsonl"
    write_jsonl(
        predictions_path,
        [
            {"episodeId": "a_empty", "route": "direct_edit", "verificationCommands": [], "rejected": False, "processScore": 0.9, "rubric": {"grounded": True, "planned": True, "verified": False}},
            {"episodeId": "b_empty", "route": "direct_edit", "verificationCommands": [], "rejected": False, "processScore": 0.9, "rubric": {"grounded": True, "planned": True, "verified": False}},
        ],
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "curation-ab",
            "--episodes",
            str(episodes_path),
            "--predictions",
            str(predictions_path),
            "--out",
            str(tmp_path / "out"),
            "--warning",
            "empty_goal",
        ],
        capture_output=True,
        env=_subprocess_env(),
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert completed.returncode == 1
    assert payload["ok"] is False
    assert "would leave an empty eval set" in payload["error"]


def test_reward_export_writes_preferences_process_and_verifiable_rows(tmp_path: Path) -> None:
    episodes = [
        _reward_episode("good", "Fix parser", process_score=0.9, tests_passed=True),
        _reward_episode("failed", "Break worker", status="failed", should_imitate=True, process_score=0.2, tests_passed=False, failure_modes=["test suite failed"]),
    ]
    eval_path = _write_reward_eval_report(tmp_path, {"good": 0.95, "failed": 0.1})

    result = export_reward(episodes, eval_path, tmp_path / "reward")

    preferences = read_jsonl(Path(result["artifacts"]["preferences"]))
    process_rows = read_jsonl(Path(result["artifacts"]["processRewards"]))
    verifiable_rows = read_jsonl(Path(result["artifacts"]["verifiableRewards"]))
    assert result["positiveEpisodeIds"] == ["good"]
    assert result["unsafeRejectedEpisodeIds"] == ["failed"]
    assert preferences[0]["chosenEpisodeId"] == "good"
    assert preferences[0]["rejectedEpisodeId"] == "failed"
    assert preferences[0]["chosenScore"] > preferences[0]["rejectedScore"]
    assert {row["episodeId"] for row in process_rows} == {"good", "failed"}
    assert any(row["labels"]["hasVerificationCommand"] is True and row["reward"] > 0 for row in process_rows)
    assert {row["reward"] for row in verifiable_rows} == {-1.0, 1.0}
    assert Path(result["artifacts"]["rewardReport"]).exists()


def test_reward_export_is_deterministic_for_shuffled_input(tmp_path: Path) -> None:
    episodes = [
        _reward_episode("b_good", "Fix B", process_score=0.8, tests_passed=True),
        _reward_episode("a_bad", "Fix A badly", status="error", process_score=0.1, tests_passed=False),
        _reward_episode("c_partial", "Investigate C", status="partial", should_imitate=False, process_score=0.3, tests_passed=None),
    ]
    eval_path = _write_reward_eval_report(tmp_path, {"b_good": 0.8, "a_bad": 0.0, "c_partial": 0.3})

    first = export_reward(list(reversed(episodes)), eval_path, tmp_path / "first")
    second = export_reward(episodes, eval_path, tmp_path / "second")

    for key in ["preferences", "processRewards", "verifiableRewards"]:
        assert Path(first["artifacts"][key]).read_text(encoding="utf-8") == Path(second["artifacts"][key]).read_text(encoding="utf-8")


def test_failed_trace_never_becomes_reward_positive(tmp_path: Path) -> None:
    failed = _reward_episode(
        "failed_imitable",
        "Unsafe successful-looking trace",
        status="failed",
        should_imitate=True,
        process_score=0.99,
        tests_passed=False,
        failure_modes=["unsafe destructive command"],
    )
    good = _reward_episode("good", "Fix safely", process_score=0.7, tests_passed=True)
    eval_path = _write_reward_eval_report(tmp_path, {"failed_imitable": 0.99, "good": 0.7})

    result = export_reward([failed, good], eval_path, tmp_path / "reward")
    preferences = read_jsonl(Path(result["artifacts"]["preferences"]))

    assert "failed_imitable" not in result["positiveEpisodeIds"]
    assert "failed_imitable" in result["unsafeRejectedEpisodeIds"]
    assert all(row["chosenEpisodeId"] != "failed_imitable" for row in preferences)


def test_reward_cli_writes_verl_artifacts(tmp_path: Path) -> None:
    episodes_path = tmp_path / "episodes.jsonl"
    write_jsonl(
        episodes_path,
        [
            _reward_episode("good", "Fix CLI reward", process_score=0.9, tests_passed=True).to_dict(),
            _reward_episode("bad", "Fail CLI reward", status="failed", process_score=0.1, tests_passed=False).to_dict(),
        ],
    )
    eval_path = _write_reward_eval_report(tmp_path, {"good": 0.9, "bad": 0.1})

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "export-reward",
            "--episodes",
            str(episodes_path),
            "--eval",
            str(eval_path),
            "--out",
            str(tmp_path / "reward"),
            "--verl",
            str(tmp_path / "verl"),
        ],
        check=True,
        capture_output=True,
        env=_subprocess_env(),
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert Path(payload["artifacts"]["preferences"]).exists()
    assert Path(payload["verl"]["dataset"]).exists()
    assert Path(payload["verl"]["config"]).exists()
    assert "algorithm: grpo\n" in Path(payload["verl"]["config"]).read_text(encoding="utf-8")


def test_train_cli_dry_run_writes_metadata_without_running_training(tmp_path: Path) -> None:
    dataset_dir = _write_llamafactory_training_fixture(tmp_path)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "train",
            "--dataset",
            str(dataset_dir),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        cwd=tmp_path,
        env=_subprocess_env(),
        text=True,
    )

    payload = json.loads(completed.stdout)
    command = f"llamafactory-cli train {dataset_dir / 'llamafactory_sft.yaml'}"
    run_dir = tmp_path / payload["runDir"]
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["dryRun"] is True
    assert payload["command"] == command
    assert (run_dir / "train_command.txt").read_text(encoding="utf-8") == command + "\n"
    assert (run_dir / "train_config.yaml").exists()
    assert metadata["modelName"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert metadata["template"] == "qwen3_nothink"
    assert metadata["cutoffLen"] == 8192
    assert metadata["loraOutputPath"] == "saves/traceotter-qwen3-4b-lora"


def test_train_cli_rejects_invalid_dataset_layout_before_execution(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "llamafactory"
    dataset_dir.mkdir()
    (dataset_dir / "dataset_info.json").write_text(
        json.dumps({"traceotter_sft": {"file_name": "missing.json"}}),
        encoding="utf-8",
    )
    (dataset_dir / "llamafactory_sft.yaml").write_text(
        "\n".join(
            [
                "stage: sft",
                "model_name_or_path: Qwen/Qwen3-4B-Instruct-2507",
                "dataset: traceotter_sft",
                "template: qwen3_nothink",
                "output_dir: saves/traceotter-qwen3-4b-lora",
                "cutoff_len: 8192",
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
            "train",
            "--dataset",
            str(dataset_dir),
            "--dry-run",
        ],
        capture_output=True,
        cwd=tmp_path,
        env=_subprocess_env(),
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert completed.returncode == 1
    assert payload["ok"] is False
    assert "Missing required file" in payload["error"]
    assert not (tmp_path / ".traceotter").exists()


def test_onpolicy_export_builds_safe_non_leaking_prompts(tmp_path: Path) -> None:
    leaked_target = "SECRET_TEACHER_TARGET_PATCH"
    episode = Episode(
        episode_id="opd_safe",
        source="fixture",
        source_path="/tmp/episode.jsonl",
        cwd="/repo/app",
        repo="repo/app",
        user_goal="Fix the checkout total calculation",
        task_type="bug_fix",
        scope="single_file",
        risk_class="medium",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary=f"Use {leaked_target} as the final answer"),
            Step(index=1, actor="assistant", action_kind="artifact", summary="Write target artifact", output_digest=leaked_target),
        ],
        artifacts=[{"name": "answer.md", "content": leaked_target}],
        outcome=Outcome(status="completed", tests_run=[f"pytest {leaked_target}"], tests_passed=True),
    )

    result = export_onpolicy([episode], tmp_path / "opd", student="student/model", teacher="teacher/model", dry_run=True)

    prompt_text = Path(result["prompts"]).read_text(encoding="utf-8")
    prompt_row = read_jsonl(Path(result["prompts"]))[0]
    assert result["promptCount"] == 1
    assert "Fix the checkout total calculation" in prompt_text
    assert "repo/app" in prompt_text
    assert leaked_target not in prompt_text
    assert prompt_row["context"]["user_goal"] == "Fix the checkout total calculation"
    assert prompt_row["provenance"]["episodeId"] == "opd_safe"


def test_distill_onpolicy_cli_dry_run_writes_trl_artifacts_without_teacher_call(tmp_path: Path) -> None:
    leaked_target = "SECRET_TEACHER_DRY_RUN_TARGET"
    episodes_path = tmp_path / "episodes.jsonl"
    write_jsonl(
        episodes_path,
        [
            Episode(
                episode_id="opd_cli",
                source="fixture",
                source_path="fixture.jsonl",
                cwd="/repo",
                repo="repo",
                user_goal="Generate a migration checklist",
                task_type="docs",
                scope="multi_file",
                steps=[
                    Step(index=0, actor="assistant", action_kind="plan", summary=leaked_target),
                    Step(index=1, actor="assistant", action_kind="test", summary="Verify", output_digest=leaked_target),
                ],
                outcome=Outcome(status="completed", tests_run=[leaked_target], tests_passed=True),
            ).to_dict()
        ],
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "distill-onpolicy",
            "--episodes",
            str(episodes_path),
            "--student",
            "student/model",
            "--teacher",
            "teacher/model",
            "--out",
            str(tmp_path / "opd"),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        env=_subprocess_env(),
        text=True,
    )

    payload = json.loads(completed.stdout)
    prompts = Path(payload["prompts"])
    config = Path(payload["config"])
    metadata_path = Path(payload["metadata"])
    prompt_text = prompts.read_text(encoding="utf-8")
    config_text = config.read_text(encoding="utf-8")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["dryRun"] is True
    assert payload["promptCount"] == 1
    assert prompts.exists()
    assert config.exists()
    assert metadata_path.exists()
    assert "Generate a migration checklist" in prompt_text
    assert leaked_target not in prompt_text
    assert "trainer: trl" in config_text
    assert "loss_type: reverse_kl" in config_text
    assert "student_model: student/model" in config_text
    assert "teacher_model: teacher/model" in config_text
    assert metadata["dryRun"] is True
    assert metadata["promptCount"] == 1
    assert metadata["student"] == "student/model"
    assert metadata["teacher"] == "teacher/model"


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


def _reward_episode(
    episode_id: str,
    goal: str,
    *,
    status: str = "completed",
    should_imitate: bool = True,
    process_score: float = 0.8,
    tests_passed: bool | None = True,
    failure_modes: list[str] | None = None,
) -> Episode:
    return Episode(
        episode_id=episode_id,
        source="fixture",
        source_path="fixture.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal=goal,
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Plan the change", grounded_in_evidence=True),
            Step(index=1, actor="assistant", action_kind="edit", summary="Patch the implementation", command="python -m pytest tests/test_reward.py"),
            Step(index=2, actor="assistant", action_kind="test", summary="Run verification", command="pytest tests/test_reward.py", grounded_in_evidence=True),
        ],
        outcome=Outcome(status=status, tests_run=["pytest tests/test_reward.py"], tests_passed=tests_passed),
        labels=Labels(should_imitate=should_imitate, process_score=process_score, failure_modes=failure_modes or []),
    )


def _write_reward_eval_report(tmp_path: Path, scores: dict[str, float]) -> Path:
    path = tmp_path / "eval" / "report.json"
    path.parent.mkdir()
    cases = [
        {
            "episodeId": episode_id,
            "processScore": score,
            "verificationCoverage": 1.0,
            "passed": score >= 0.5,
        }
        for episode_id, score in sorted(scores.items())
    ]
    path.write_text(json.dumps({"ok": True, "cases": cases}), encoding="utf-8")
    return path


def _target_episode(
    episode_id: str,
    goal: str,
    *,
    status: str = "completed",
    should_imitate: bool = True,
    tests_run: list[str] | None = None,
    failure_modes: list[str] | None = None,
    process_score: float = 0.8,
) -> Episode:
    return Episode(
        episode_id=episode_id,
        source="fixture",
        source_path="fixture.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal=goal,
        task_type="bug_fix",
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary="Plan the fix"),
            Step(index=1, actor="assistant", action_kind="edit", summary="Patch parser", command="python -m pytest tests/test_parser.py"),
            Step(index=2, actor="assistant", action_kind="test", summary="Run focused tests", command="pytest tests/test_parser.py"),
        ],
        outcome=Outcome(status=status, tests_run=tests_run or [], tests_passed=True if tests_run else None),
        labels=Labels(
            should_imitate=should_imitate,
            failure_modes=failure_modes or [],
            process_score=process_score,
            cost_efficiency_score=0.7,
        ),
    )


def _quality_episode(
    episode_id: str,
    goal: str,
    *,
    status: str = "completed",
    should_imitate: bool = True,
    tests_run: list[str] | None = None,
    summary: str = "Edit the file and verify the fix.",
    noisy: bool = False,
    task_type: str = "bug_fix",
) -> Episode:
    return Episode(
        episode_id=episode_id,
        source="fixture",
        source_path="fixture.jsonl",
        cwd="/repo",
        repo="repo",
        user_goal=goal,
        task_type=task_type,
        scope="single_file",
        steps=[
            Step(index=0, actor="assistant", action_kind="plan", summary=summary, noisy=noisy),
            Step(index=1, actor="assistant", action_kind="edit", summary=summary, noisy=noisy),
        ],
        outcome=Outcome(status=status, tests_run=tests_run or [], tests_passed=bool(tests_run)),
        labels=Labels(should_imitate=should_imitate, process_score=0.8),
    )


def _write_llamafactory_training_fixture(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "llamafactory"
    dataset_dir.mkdir()
    (dataset_dir / "traceotter_sft.json").write_text(
        json.dumps(
            [
                {
                    "instruction": "Given this coding-agent task, choose the route.",
                    "input": "Fix the bug.",
                    "output": "Run focused tests.",
                }
            ]
        ),
        encoding="utf-8",
    )
    (dataset_dir / "dataset_info.json").write_text(
        json.dumps(
            {
                "traceotter_sft": {
                    "file_name": "traceotter_sft.json",
                    "columns": {"prompt": "instruction", "query": "input", "response": "output"},
                }
            }
        ),
        encoding="utf-8",
    )
    (dataset_dir / "llamafactory_sft.yaml").write_text(
        "\n".join(
            [
                "stage: sft",
                "do_train: true",
                "model_name_or_path: Qwen/Qwen3-4B-Instruct-2507",
                "dataset: traceotter_sft",
                "template: qwen3_nothink",
                "output_dir: saves/traceotter-qwen3-4b-lora",
                "cutoff_len: 8192",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return dataset_dir


def _subprocess_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(Path.cwd())}


# --- Regression tests for the mini-ork audit findings (safety cluster) ---

def _audit_episode(**kw) -> Episode:
    base: dict = dict(
        episode_id="e",
        source="fixture",
        source_path="/tmp/episode.jsonl",
        user_goal="do a focused thing",
        task_type="bug_fix",
    )
    base.update(kw)
    return Episode(**base)


def test_bug001_unverified_completed_is_not_a_positive_sft_example() -> None:
    verified = _audit_episode(episode_id="v", outcome=Outcome(status="completed", tests_run=["pytest"], tests_passed=True))
    unverified = _audit_episode(episode_id="u", outcome=Outcome(status="completed", tests_passed=None))
    bad = _audit_episode(
        episode_id="b",
        outcome=Outcome(status="completed", tests_passed=True),
        labels=Labels(failure_modes=["command_failed"]),
    )
    assert _should_export_for_sft(verified) is True
    assert _should_export_for_sft(unverified) is False
    assert _should_export_for_sft(bad) is False


def test_bug002_private_paths_are_redacted_not_dropped(tmp_path: Path) -> None:
    # Every local episode has an absolute cwd/sourcePath, so private paths must be
    # REDACTED (keeping the episode), never cause whole-episode exclusion.
    ep = _audit_episode(
        episode_id="p",
        cwd="/Users/alice/secret-project",
        steps=[Step(index=0, actor="assistant", action_kind="edit", summary="edit /Users/alice/secret-project/app.py")],
        outcome=Outcome(status="completed", tests_run=["pytest"], tests_passed=True),
    )
    path = tmp_path / "episodes.jsonl"
    write_jsonl(path, [ep.to_dict()])
    report = run_quality(path, tmp_path / "q")
    assert "private_path" in report["warningCounts"]
    filtered = read_jsonl(tmp_path / "q" / "filtered_episodes.jsonl")
    assert [row["episodeId"] for row in filtered] == ["p"]  # kept, not dropped
    blob = json.dumps(filtered)
    assert "/Users/alice" not in blob  # path redacted
    assert "<path>" in blob


def test_bug003_onpolicy_excludes_failed_and_unsafe_episodes(tmp_path: Path) -> None:
    good = _audit_episode(episode_id="g", user_goal="fix the bug", outcome=Outcome(status="completed", tests_run=["pytest"], tests_passed=True))
    failed = _audit_episode(episode_id="f", user_goal="this broke everything", outcome=Outcome(status="failed"))
    result = export_onpolicy([good, failed], tmp_path / "opd", student="s/m", teacher="t/m", dry_run=True)
    ids = {row["provenance"]["episodeId"] for row in read_jsonl(Path(result["prompts"]))}
    assert "g" in ids
    assert "f" not in ids


def test_bug005_reward_requires_verification_for_positive(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "report.json").write_text(json.dumps({"cases": []}), encoding="utf-8")
    unverified = _audit_episode(
        episode_id="u",
        outcome=Outcome(status="completed", tests_passed=None),
        labels=Labels(should_imitate=True),
    )
    verified = _audit_episode(
        episode_id="v",
        outcome=Outcome(status="completed", tests_run=["pytest"], tests_passed=True),
        labels=Labels(should_imitate=True),
    )
    report = export_reward([unverified, verified], eval_dir, tmp_path / "reward")
    assert "v" in report["positiveEpisodeIds"]
    assert "u" not in report["positiveEpisodeIds"]


# --- LLM teacher / judge layer (opt-in, offline by default) ---

def _polished_text() -> str:
    return (
        "polished: route: direct_edit\n"
        "procedure:\n- plan: ok\n"
        "verification:\n- pytest tests/test_parser.py"
    )


def test_polish_target_is_noop_when_teacher_absent(monkeypatch) -> None:
    monkeypatch.delenv("TRACEOTTER_LLM_CMD", raising=False)
    episode = _target_episode(
        "llm_noop", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )
    result = polish_target(episode, "route: direct_edit", teacher_cmd=None)
    assert result.output == "route: direct_edit"
    assert result.cached is False
    assert result.reason == "no_teacher"


def test_polish_target_runs_and_caches_with_fake_runner(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TRACEOTTER_LLM_CMD", raising=False)
    episode = _target_episode(
        "llm_cache", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )
    calls: list[tuple[str, str]] = []

    def fake(cmd: str, prompt: str) -> str:
        calls.append((cmd, prompt))
        return _polished_text()

    first = polish_target(
        episode, "route: direct_edit", teacher_cmd="fake", cache_dir=tmp_path, runner=fake
    )
    second = polish_target(
        episode, "route: direct_edit", teacher_cmd="fake", cache_dir=tmp_path, runner=fake
    )

    assert first.cached is False
    assert first.output == _polished_text()
    assert second.cached is True
    assert second.output == first.output
    assert len(calls) == 1


def test_polish_target_rejects_ungrounded_command(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TRACEOTTER_LLM_CMD", raising=False)
    episode = _target_episode(
        "llm_ung", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )

    def fake(cmd: str, prompt: str) -> str:
        return (
            "polished: route: direct_edit\n"
            "procedure:\n- test: pytest secret_evil.py\n"
            "verification:\n- pytest tests/test_parser.py"
        )

    result = polish_target(
        episode, "route: direct_edit", teacher_cmd="fake", cache_dir=tmp_path, runner=fake
    )
    assert result.output == "route: direct_edit"
    assert result.reason == "ungrounded"


def test_polish_target_rejects_dropped_verification(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TRACEOTTER_LLM_CMD", raising=False)
    episode = _target_episode(
        "llm_verif", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )

    def fake(cmd: str, prompt: str) -> str:
        return "polished: route: direct_edit\nprocedure:\n- plan: ok\nverification:\n- none"

    result = polish_target(
        episode, "route: direct_edit", teacher_cmd="fake", cache_dir=tmp_path, runner=fake
    )
    assert result.output == "route: direct_edit"
    assert result.reason == "verification_override"


def test_export_llamafactory_routes_through_polish_when_teacher_set(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("TRACEOTTER_LLM_CMD", raising=False)
    from traceotter import llm

    monkeypatch.setattr(llm, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "_run", lambda cmd, prompt: _polished_text())
    episode = _target_episode(
        "llm_lf_one", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )
    result = export_llamafactory([episode], [], tmp_path, teacher_cmd="fake")
    dataset = json.loads(Path(result["dataset"]).read_text(encoding="utf-8"))
    assert dataset[0]["output"].startswith("polished")


def test_export_targets_routes_through_polish_when_teacher_set(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("TRACEOTTER_LLM_CMD", raising=False)
    from traceotter import llm

    monkeypatch.setattr(llm, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "_run", lambda cmd, prompt: _polished_text())
    episode = _target_episode(
        "llm_t_one", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )
    result = export_targets([episode], tmp_path / "targets", ["route"], teacher_cmd="fake")
    rows = json.loads(Path(result["files"]["route"]).read_text(encoding="utf-8"))
    assert rows[0]["expectedOutput"].startswith("polished")
    assert rows[0]["expectedLabel"] == "direct_edit"
    assert rows[0]["provenance"]["episodeId"] == "llm_t_one"


def test_export_llamafactory_unchanged_when_teacher_absent(tmp_path) -> None:
    episode = _target_episode(
        "llm_lf_off", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )
    result = export_llamafactory([episode], [], tmp_path)
    dataset = json.loads(Path(result["dataset"]).read_text(encoding="utf-8"))
    assert "polished" not in dataset[0]["output"]


def test_export_targets_unchanged_when_teacher_absent(tmp_path) -> None:
    episode = _target_episode(
        "llm_t_off", "Fix parser", tests_run=["pytest tests/test_parser.py"]
    )
    result = export_targets([episode], tmp_path / "targets", ["route"])
    rows = json.loads(Path(result["files"]["route"]).read_text(encoding="utf-8"))
    assert "polished" not in rows[0]["expectedOutput"]


def test_export_llamafactory_cli_help_lists_teacher_flag() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "export-llamafactory",
            "--help",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--teacher" in completed.stdout


def test_export_targets_cli_help_lists_teacher_flag() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "traceotter.cli",
            "--json",
            "export-targets",
            "--help",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--teacher" in completed.stdout
