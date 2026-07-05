"""Circularity-guard tests for the grounded outcome labels (proof-integrity P1.2-P1.4).

Was: `outcome.status` keyword-matched from the text; `process_score` a near-
constant step function; tool reliability unused.
Now: status + process_score derive from REAL execution signals (tool_result
errors, failure modes, final step). These tests FAIL if a label becomes a
function of the task text or stops responding to real execution signal.
"""
from __future__ import annotations

import json
from pathlib import Path

from traceotter.adapters import parse_file


def _session(tmp_path: Path, name: str, goal: str, tool_errors: list[bool]) -> Path:
    """A Claude session: a goal, N tool_result blocks (is_error per list), a final."""
    rows = [{"cwd": "/w", "timestamp": "2026-01-01T00:00:00Z",
             "message": {"role": "user", "content": goal}}]
    for err in tool_errors:
        rows.append({"cwd": "/w", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t", "content": "out", "is_error": err}]}})
    rows.append({"cwd": "/w", "message": {"role": "assistant", "content": "final: done",
                                          "usage": {"input_tokens": 1000, "output_tokens": 100}}})
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def _labels(path: Path):
    ep = parse_file(path)
    return ep.outcome.status, ep.labels.process_score, ep.outcome.tool_calls, ep.outcome.tool_errors


def test_tool_stats_are_real(tmp_path):
    _, _, calls, errors = _labels(_session(tmp_path, "s", "do a task", [False, True, False]))
    assert calls == 3 and errors == 1  # counted from real tool_result blocks


def test_status_is_independent_of_task_keywords(tmp_path):
    # SAME execution (identical tool results), task text loaded with the OLD
    # status/route keywords vs plain. Status + process_score must be identical —
    # proving they are NOT keyword-matched from the text (the circular bug).
    plain = _labels(_session(tmp_path, "plain", "do the thing", [False, False]))
    loaded = _labels(_session(tmp_path, "loaded",
                              "APPROVE completed review docs worktree orchestration", [False, False]))
    assert plain[0] == loaded[0]           # status identical
    assert plain[1] == loaded[1]           # process_score identical


def test_process_score_responds_to_real_tool_errors(tmp_path):
    # more real tool errors → lower process_score (it tracks real reliability)
    clean = _labels(_session(tmp_path, "clean", "task", [False, False, False, False]))
    broken = _labels(_session(tmp_path, "broken", "task", [True, True, True, True]))
    assert clean[1] > broken[1]            # process_score drops with real errors
    assert clean[1] != broken[1]           # not a constant


def test_status_reflects_real_reliability_not_text(tmp_path):
    # a run whose tools mostly errored is not "completed", regardless of a
    # success-word in the goal
    mostly_failed = _labels(_session(tmp_path, "mf", "completed successfully APPROVE",
                                     [True, True, True, False]))
    assert mostly_failed[0] != "completed"  # high tool-error rate → not completed
    clean = _labels(_session(tmp_path, "ok", "no success words here", [False]))
    assert clean[0] == "completed"          # clean run + final → completed


def test_process_score_not_the_old_step_function(tmp_path):
    # the old score took values in {0.2,0.4,0.6,0.8}; the grounded one is a
    # continuous composite of real signals → produces off-grid values
    vals = {_labels(_session(tmp_path, f"e{i}", "t", [False] * i + [True]))[1]
            for i in range(1, 6)}
    assert len(vals) >= 3                    # varies across real inputs
    assert any(round(v, 4) not in {0.2, 0.4, 0.6, 0.8, 1.0} for v in vals)


def test_expected_route_independent_of_goal_keywords(tmp_path):
    """The grounded route follows the ACTIONS taken, not keywords in the task —
    so the old circular route (keyword-match user_goal) can never come back."""
    from traceotter.eval import _expected_route
    from traceotter.models import Episode, Step, Outcome, Labels

    def mk(goal, command):
        return Episode(episode_id="x", source="f", source_path="/t", user_goal=goal,
                       task_type="bug_fix", scope="s",
                       steps=[Step(index=0, actor="assistant", action_kind="edit",
                                   summary="did work", command=command)],
                       outcome=Outcome(), labels=Labels())

    # SAME action (an edit), wildly different goal keywords → SAME route
    assert (_expected_route(mk("write documentation and review the docs", "edit foo.py"))
            == _expected_route(mk("orchestrate a swarm worktree", "edit foo.py"))
            == _expected_route(mk("fix the bug", "edit foo.py"))
            == "direct_edit")
    # route follows the ACTION: a worktree command routes to worktree even if the
    # goal says nothing about worktrees
    assert _expected_route(mk("just a normal fix", "git worktree add ../wt")) == "worktree"
