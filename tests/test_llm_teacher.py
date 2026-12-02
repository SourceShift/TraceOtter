"""The teacher command runs as a shell-split argv with the prompt on stdin, and
only accepted output is cached."""

from __future__ import annotations

import json
import subprocess
import sys

from traceotter.llm import _run, polish_target
from traceotter.models import Episode, Outcome


def _episode():
    return Episode(episode_id="e1", source="claude_jsonl", source_path="s.jsonl", cwd="/w", repo="app",
                   user_goal="Fix parser", task_type="bug_fix", scope="unknown", steps=[],
                   outcome=Outcome(status="completed", tests_run=["pytest tests/test_parser.py"]))


def test_a_teacher_command_with_arguments_reads_the_prompt_on_stdin():
    echo_stdin = f"{sys.executable} -c 'import sys; print(sys.stdin.read().upper())'"
    assert _run(echo_stdin, "route: x").strip() == "ROUTE: X"


def test_a_failed_teacher_call_is_retried_next_time(tmp_path):
    calls = []

    def flaky(cmd, prompt):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 60)
        return "polished: route: direct_edit\nverification:\n- pytest tests/test_parser.py"

    first = polish_target(_episode(), "route: direct_edit", teacher_cmd="t", cache_dir=tmp_path, runner=flaky)
    second = polish_target(_episode(), "route: direct_edit", teacher_cmd="t", cache_dir=tmp_path, runner=flaky)
    assert first.reason == "runner_error"
    assert second.reason == "ok" and second.output.startswith("polished")
    assert len(calls) == 2


def test_a_cached_rejection_from_an_older_version_is_not_a_hit(tmp_path):
    seen = []

    def teacher(cmd, prompt):
        seen.append(prompt)
        return "polished: route: direct_edit\nverification:\n- pytest tests/test_parser.py"

    polish_target(_episode(), "route: direct_edit", teacher_cmd="t", cache_dir=tmp_path, runner=teacher)
    [entry] = tmp_path.glob("*.json")
    entry.write_text(json.dumps({"draft": "route: direct_edit", "output": "route: direct_edit",
                                 "reason": "runner_error: boom"}))
    again = polish_target(_episode(), "route: direct_edit", teacher_cmd="t", cache_dir=tmp_path, runner=teacher)
    assert again.output.startswith("polished") and len(seen) == 2
