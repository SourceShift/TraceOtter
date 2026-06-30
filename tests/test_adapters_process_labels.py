"""Process-aware label derivation in `traceotter.adapters`."""

from __future__ import annotations

import json
from pathlib import Path

from traceotter.adapters import (
    _finish_episode,
    _grounding_ratio,
    _has_redundant_loop,
    _is_verification_command,
    _verification_commands,
    parse_file,
)
from traceotter.models import Step


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_verification_backfilled_from_command_when_tests_run_empty(tmp_path: Path) -> None:
    path = tmp_path / "rollout-make-test.jsonl"
    rows = [
        {"timestamp": "2026-02-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/app"}},
        {"timestamp": "2026-02-01T00:00:01Z", "type": "response_item", "payload": {"role": "user", "content": "Add a Makefile test target"}},
        {
            "timestamp": "2026-02-01T00:00:02Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Running the new make target"},
                    {"type": "tool_call", "input": {"command": "make test"}},
                ],
            },
        },
        {
            "timestamp": "2026-02-01T00:00:03Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Compile-check the module too"},
                    {"type": "tool_call", "input": {"command": "python -m py_compile app/main.py"}},
                ],
            },
        },
        {"timestamp": "2026-02-01T00:00:04Z", "type": "response_item", "payload": {"role": "assistant", "content": "final: ship it"}},
    ]
    _write_jsonl(path, rows)

    episode = parse_file(path)

    assert episode is not None
    assert episode.outcome.status == "completed"
    assert episode.outcome.tests_run, "tests_run should be backfilled from verification commands"
    assert any("make test" in cmd for cmd in episode.outcome.tests_run)
    assert any("py_compile" in cmd for cmd in episode.outcome.tests_run)
    assert episode.labels.should_imitate is True


def test_verification_helper_recognizes_all_requested_commands() -> None:
    samples = [
        "pytest tests/test_app.py -q",
        "go test ./pkg/...",
        "cargo test --release",
        "npm test --silent",
        "pnpm vitest run",
        "python -m py_compile app/server.py",
        "make test",
    ]
    for sample in samples:
        assert _is_verification_command(sample), f"expected verification match for {sample!r}"


def test_redundant_loop_command_repetition_adds_failure_mode(tmp_path: Path) -> None:
    path = tmp_path / "rollout-loop.jsonl"
    rows = [
        {"timestamp": "2026-03-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/app"}},
        {"timestamp": "2026-03-01T00:00:01Z", "type": "response_item", "payload": {"role": "user", "content": "Debug the build"}},
        {
            "timestamp": "2026-03-01T00:00:02Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "first attempt"},
                    {"type": "tool_call", "input": {"command": "python -m pytest tests/test_app.py"}},
                ],
            },
        },
        {
            "timestamp": "2026-03-01T00:00:03Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "retry the same command"},
                    {"type": "tool_call", "input": {"command": "python -m pytest tests/test_app.py"}},
                ],
            },
        },
        {
            "timestamp": "2026-03-01T00:00:04Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "retry once more"},
                    {"type": "tool_call", "input": {"command": "python -m pytest tests/test_app.py"}},
                ],
            },
        },
        {"timestamp": "2026-03-01T00:00:05Z", "type": "response_item", "payload": {"role": "assistant", "content": "final: green"}},
    ]
    _write_jsonl(path, rows)

    episode = parse_file(path)

    assert episode is not None
    assert "redundant_loop" in episode.labels.failure_modes
    failure_modes_count = episode.labels.failure_modes.count("redundant_loop")
    assert failure_modes_count == 1


def test_redundant_loop_helper_detects_consecutive_summaries() -> None:
    steps = [
        Step(index=0, actor="assistant", action_kind="tool", summary="retry the build"),
        Step(index=1, actor="assistant", action_kind="tool", summary="retry the build"),
        Step(index=2, actor="assistant", action_kind="tool", summary="retry the build"),
    ]
    assert _has_redundant_loop(steps) is True


def test_redundant_loop_helper_clean_when_below_threshold() -> None:
    steps = [
        Step(index=0, actor="assistant", action_kind="tool", summary="retry the build"),
        Step(index=1, actor="assistant", action_kind="tool", summary="retry the build"),
    ]
    assert _has_redundant_loop(steps) is False


def test_should_imitate_false_when_verification_missing(tmp_path: Path) -> None:
    path = tmp_path / "rollout-no-verify.jsonl"
    rows = [
        {"timestamp": "2026-04-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/app"}},
        {"timestamp": "2026-04-01T00:00:01Z", "type": "response_item", "payload": {"role": "user", "content": "Touch a file"}},
        {
            "timestamp": "2026-04-01T00:00:02Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "edit then close"},
                    {"type": "tool_call", "input": {"command": "echo done"}},
                ],
            },
        },
        {"timestamp": "2026-04-01T00:00:03Z", "type": "response_item", "payload": {"role": "assistant", "content": "final: shipped"}},
    ]
    _write_jsonl(path, rows)

    episode = parse_file(path)

    assert episode is not None
    assert episode.outcome.status == "completed"
    assert episode.outcome.tests_run == []
    assert episode.labels.should_imitate is False


def test_should_imitate_false_when_redundant_loop_detected(tmp_path: Path) -> None:
    path = tmp_path / "rollout-imitable-but-loops.jsonl"
    rows = [
        {"timestamp": "2026-05-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/app"}},
        {"timestamp": "2026-05-01T00:00:01Z", "type": "response_item", "payload": {"role": "user", "content": "Fix the suite"}},
        {
            "timestamp": "2026-05-01T00:00:02Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "running pytest"},
                    {"type": "tool_call", "input": {"command": "pytest tests/test_x.py"}},
                ],
            },
        },
        {
            "timestamp": "2026-05-01T00:00:03Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "still running"},
                    {"type": "tool_call", "input": {"command": "pytest tests/test_x.py"}},
                ],
            },
        },
        {
            "timestamp": "2026-05-01T00:00:04Z",
            "type": "response_item",
            "payload": {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "and again"},
                    {"type": "tool_call", "input": {"command": "pytest tests/test_x.py"}},
                ],
            },
        },
        {"timestamp": "2026-05-01T00:00:05Z", "type": "response_item", "payload": {"role": "assistant", "content": "final: green"}},
    ]
    _write_jsonl(path, rows)

    episode = parse_file(path)

    assert episode is not None
    assert episode.outcome.status == "completed"
    assert episode.outcome.tests_run
    assert "redundant_loop" in episode.labels.failure_modes
    assert episode.labels.should_imitate is False


def test_grounding_ratio_serialized_through_camelcase_to_dict(tmp_path: Path) -> None:
    path = tmp_path / "rollout-grounding.jsonl"
    rows = [
        {"timestamp": "2026-06-01T00:00:00Z", "type": "turn_context", "payload": {"cwd": "/repo/app"}},
        {"timestamp": "2026-06-01T00:00:01Z", "type": "response_item", "payload": {"role": "user", "content": "Audit reader"}},
        {
            "timestamp": "2026-06-01T00:00:02Z",
            "type": "response_item",
            "payload": {"role": "assistant", "content": [{"type": "output_text", "text": "rg over the repo"}]},
        },
        {
            "timestamp": "2026-06-01T00:00:03Z",
            "type": "response_item",
            "payload": {"role": "assistant", "content": [{"type": "output_text", "text": "pytest tests/test_reader.py passed"}]},
        },
        {"timestamp": "2026-06-01T00:00:04Z", "type": "response_item", "payload": {"role": "assistant", "content": "final: shipped"}},
    ]
    _write_jsonl(path, rows)

    episode = parse_file(path)

    assert episode is not None
    labels_dict = episode.labels.to_dict()
    assert "groundingRatio" in labels_dict
    assert labels_dict["groundingRatio"] == episode.labels.grounding_ratio
    assert 0.0 < labels_dict["groundingRatio"] < 1.0


def test_grounding_ratio_helper_counts_truthy_steps() -> None:
    steps = [
        Step(index=0, actor="assistant", action_kind="read", summary="read", grounded_in_evidence=True),
        Step(index=1, actor="assistant", action_kind="edit", summary="edit", grounded_in_evidence=True),
        Step(index=2, actor="assistant", action_kind="other", summary="plan talk", grounded_in_evidence=False),
    ]
    assert _grounding_ratio(steps) == 2 / 3
    assert _grounding_ratio([]) == 0.0


def test_verification_commands_helper_dedups_and_preserves_order() -> None:
    steps = [
        Step(index=0, actor="assistant", action_kind="other", summary="talking", command="make test"),
        Step(index=1, actor="assistant", action_kind="other", summary="talking", command="make test"),
        Step(index=2, actor="assistant", action_kind="other", summary="talking", command="py_compile a.py"),
    ]
    detected = _verification_commands(steps)
    assert detected == ["make test", "py_compile a.py"]


def test_finish_episode_preserves_existing_failure_modes_and_dedups_redundant_loop() -> None:
    """Unit-level guard: redetection must not duplicate `redundant_loop`."""
    steps = [
        Step(index=0, actor="assistant", action_kind="final", summary="done", grounded_in_evidence=True),
        Step(index=1, actor="assistant", action_kind="tool", summary="retry", command="pytest tests/test_x.py"),
        Step(index=2, actor="assistant", action_kind="tool", summary="retry", command="pytest tests/test_x.py"),
        Step(index=3, actor="assistant", action_kind="tool", summary="retry", command="pytest tests/test_x.py"),
    ]
    episode = _finish_episode(
        Path("/tmp/fixture.jsonl"),
        "fixture",
        [],
        "/repo",
        "do thing",
        steps,
        None,
        None,
    )
    assert "redundant_loop" in episode.labels.failure_modes
    assert episode.labels.failure_modes.count("redundant_loop") == 1
    assert "pytest tests/test_x.py" in episode.outcome.tests_run