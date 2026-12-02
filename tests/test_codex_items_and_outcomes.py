"""Current Codex sessions (structured items) and outcome labels grounded in signals."""

from __future__ import annotations

import json

from traceotter.adapters import _has_redundant_loop, _shell_written_files, parse_file
from traceotter.models import Step


def _item(item):
    return {"type": "event_msg", "payload": {"type": "item_completed", "item": item}}


def _command(cmd, exit_code=0, output=""):
    return _item({"type": "CommandExecution", "command": ["/bin/bash", "-lc", cmd],
                  "exit_code": exit_code, "aggregated_output": output, "status": "completed",
                  "parsed_cmd": [{"type": "unknown", "cmd": cmd}]})


def _codex_session(tmp_path, name, *items):
    rows = [
        {"type": "session_meta", "payload": {"cwd": "/repo/app"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "# AGENTS.md instructions for /repo/app <INSTRUCTIONS>"}]}},
        _item({"type": "UserMessage", "content": [{"type": "text", "text": "fix the flaky parser test"}]}),
        *items,
        _item({"type": "AgentMessage", "content": [{"type": "Text", "text": "Done: parser fixed."}]}),
    ]
    path = tmp_path / f"rollout-{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return parse_file(path)


def test_codex_items_become_commands_with_real_exit_codes(tmp_path):
    episode = _codex_session(
        tmp_path, "items",
        _command("rg -n parse src"),
        _command("pytest -q tests/test_parser.py", 1, "1 failed"),
        _command("sed -i '' 's/a/b/' src/parser.py"),
        _command("pytest -q tests/test_parser.py", 0, "3 passed"),
        _command("git commit -qm 'fix parser'"),
    )
    assert episode.user_goal == "fix the flaky parser test"
    assert episode.outcome.tool_calls == 5
    assert episode.outcome.tool_errors == 1
    assert episode.outcome.tests_passed is True  # red, then green: the last result decides
    assert episode.outcome.files_written == ["src/parser.py"]
    assert episode.outcome.committed is True
    assert episode.outcome.status == "completed"
    assert episode.labels.should_imitate is True


def test_a_codex_session_whose_last_test_fails_is_not_imitated(tmp_path):
    episode = _codex_session(
        tmp_path, "red",
        _command("pytest -q", 0, "3 passed"),
        _command("sed -i '' 's/a/b/' src/parser.py"),
        _command("pytest -q", 1, "1 failed"),
    )
    assert episode.outcome.tests_passed is False
    assert "command_failed" in episode.labels.failure_modes
    assert episode.outcome.status == "failed"
    assert episode.labels.should_imitate is False


def test_a_recovered_timeout_does_not_fail_the_session(tmp_path):
    episode = _codex_session(
        tmp_path, "recovered",
        _command("timeout 5 npm run dev", 124, "timed out"),
        _command("pytest -q", 0, "3 passed"),
    )
    assert "timeout" in episode.labels.failure_modes
    assert episode.outcome.status == "completed"


def test_a_session_ending_in_a_timeout_fails(tmp_path):
    episode = _codex_session(tmp_path, "ends-timeout", _command("pytest -q", 124, "timed out"))
    assert episode.outcome.status == "failed"


def test_shell_writes_skip_heredoc_bodies_and_dev_null():
    command = "cat > out/report.md <<'EOF'\nA[Chapter] --> B[Scaffold]\nx > y\nEOF\necho hi 2>/dev/null >> logs/run.log"
    assert _shell_written_files(command) == ["out/report.md", "logs/run.log"]
    assert _shell_written_files("python -c 'print(1)' | tee -a notes.txt") == ["notes.txt"]
    assert _shell_written_files("git diff --stat 2>&1") == []


def _step(i, command=None, kind="command"):
    return Step(index=i, actor="tool", action_kind=kind, summary=command or "", command=command)


def test_repeating_a_test_between_edits_is_not_a_loop():
    steps = [_step(0, "pytest -q"), _step(1, "x", "edit"), _step(2, "pytest -q"),
             _step(3, "y", "edit"), _step(4, "pytest -q")]
    assert _has_redundant_loop(steps) is False


def test_repeating_a_command_with_no_edit_is_a_loop():
    assert _has_redundant_loop([_step(i, "pytest -q") for i in range(3)]) is True


def test_repeated_state_checks_are_not_a_loop():
    assert _has_redundant_loop([_step(i, "git status --short --branch") for i in range(5)]) is False


def _claude_session(tmp_path, name, results, prose="final: done"):
    rows = [{"cwd": "/w", "message": {"role": "user", "content": "fix the bug"}}]
    for i, output in enumerate(results):
        rows.append({"cwd": "/w", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": "pytest -q"}}]}})
        rows.append({"cwd": "/w", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": output, "is_error": False}]}})
    rows.append({"cwd": "/w", "message": {"role": "assistant", "content": prose}})
    path = tmp_path / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return parse_file(path)


def test_claude_red_then_green_is_a_pass(tmp_path):
    assert _claude_session(tmp_path, "rg", ["1 failed", "3 passed"]).outcome.tests_passed is True


def test_claude_green_then_red_is_a_fail(tmp_path):
    assert _claude_session(tmp_path, "gr", ["3 passed", "1 failed"]).outcome.tests_passed is False


def test_words_in_prose_are_not_failure_modes(tmp_path):
    episode = _claude_session(tmp_path, "prose", ["3 passed"],
                              prose="final: the build failed earlier and the run was blocked by a timeout; fixed")
    assert episode.labels.failure_modes == []
    assert episode.outcome.status == "completed"
