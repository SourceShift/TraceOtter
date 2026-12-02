"""One verification classifier for every source, and labels that never invert."""

from __future__ import annotations

import json

import pytest

from traceotter.adapters import _TEST_FAIL_RE, is_verification_command, parse_file


@pytest.mark.parametrize("command", [
    "pytest -q tests/test_x.py",
    "python -m pytest",
    "pip install -e . && pytest -q",
    "node_modules/.bin/jest --ci",
    "npx vitest run",
    "go test ./...",
    "cargo test",
    "npm test",
    "npm run test:unit",
    "pnpm build",
    "yarn run type-check",
    "tsc --noEmit",
    "mypy traceotter",
    "ruff check .",
    "eslint src",
    "make test",
    "make check",
    "python -m py_compile foo.py",
])
def test_verification_commands_are_recognised(command):
    assert is_verification_command(command)


@pytest.mark.parametrize("command", [
    "make clean",
    "make install",
    "make",
    "git diff --check",
    "ls -check",
    "pip install pytest",
    "npm install jest",
    "cat jest.config.js",
    "cat pytest.ini",
    "ruff format .",
    "echo build complete",
    "",
])
def test_non_verification_commands_are_rejected(command):
    assert not is_verification_command(command)


@pytest.mark.parametrize("output", [
    "test result: ok. 3 passed; 0 failed",
    "Found 0 errors.",
    "12 passed, 0 errors in 1.0s",
])
def test_a_zero_count_is_not_a_failure(output):
    assert not _TEST_FAIL_RE.search(output)


@pytest.mark.parametrize("output", ["3 passed, 2 failed", "Found 2 errors.", "test result: FAILED"])
def test_a_nonzero_count_is_a_failure(output):
    assert _TEST_FAIL_RE.search(output)


def _claude_session(tmp_path, name, command, output):
    rows = [
        {"cwd": "/w", "message": {"role": "user", "content": "fix the bug"}},
        {"cwd": "/w", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": command}}]}},
        {"cwd": "/w", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": output, "is_error": False}]}},
        {"cwd": "/w", "message": {"role": "assistant", "content": "final: done"}},
    ]
    path = tmp_path / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return parse_file(path)


def _codex_session(tmp_path, name, command, exit_code):
    rows = [
        {"type": "turn_context", "payload": {"cwd": "/w"}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
                                              "call_id": "c1",
                                              "arguments": json.dumps({"cmd": command})}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1",
                                              "output": f"exited with code {exit_code}"}},
    ]
    path = tmp_path / f"rollout-{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return parse_file(path)


@pytest.mark.parametrize("command,counts", [("make test", True), ("make clean", False),
                                            ("git diff --check", False)])
def test_claude_and_codex_agree_on_what_counts_as_a_test(tmp_path, command, counts):
    claude = _claude_session(tmp_path, "claude", command, "ok")
    codex = _codex_session(tmp_path, "codex", command, 0)
    assert bool(claude.outcome.tests_run) is counts
    assert (codex.outcome.tests_passed is True) is counts


def test_a_run_whose_tests_failed_is_never_imitated(tmp_path):
    episode = _claude_session(tmp_path, "failing", "pytest -q", "3 passed, 2 failed in 0.4s")
    assert episode.outcome.tests_passed is False
    assert episode.labels.should_imitate is False


def test_a_run_whose_tests_passed_can_be_imitated(tmp_path):
    episode = _claude_session(tmp_path, "passing", "pytest -q", "5 passed in 0.4s")
    assert episode.outcome.tests_passed is True
    assert episode.labels.should_imitate is True
