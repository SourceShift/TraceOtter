"""Reloading episodes.jsonl keeps every field, including the grounded signals."""

from __future__ import annotations

import json

from traceotter.cli import _episodes_from_jsonl
from traceotter.mix import _episode_from_traceotter_row
from traceotter.models import Episode, Labels, Outcome, Step


def _full_episode() -> Episode:
    return Episode(
        episode_id="ep_full",
        source="claude_jsonl",
        source_path="~/history/a.jsonl",
        cwd="~/ps/app",
        repo="app",
        started_at="2026-01-01T00:00:00Z",
        ended_at="2026-01-01T00:05:00Z",
        user_goal="fix the bug",
        task_type="bug_fix",
        scope="multi_file",
        risk_class="low",
        steps=[Step(index=0, actor="assistant", action_kind="test", summary="ran tests",
                    command="pytest -q", files=["a.py"], output_digest="sha:1",
                    grounded_in_evidence=True, reversible=False, noisy=True)],
        artifacts=[{"kind": "diff"}],
        outcome=Outcome(status="completed", tests_run=["pytest -q"], tests_passed=True,
                        committed=True, residual_risk=["none"], input_tokens=1200,
                        output_tokens=300, cost_usd=0.42, tool_calls=9, tool_errors=1,
                        files_written=["a.py"], files_read=["b.py"]),
        labels=Labels(should_imitate=True, useful_skill_candidates=["run tests"],
                      failure_modes=["redundant_loop"], user_preference_signals=["terse"],
                      process_score=0.8, cost_efficiency_score=0.16, grounding_ratio=0.75),
    )


def test_from_dict_is_the_exact_inverse_of_to_dict():
    episode = _full_episode()
    assert Episode.from_dict(episode.to_dict()).to_dict() == episode.to_dict()


def test_older_step_key_spellings_still_load():
    step = Step.from_dict({"index": 2, "actor": "a", "actionKind": "edit", "summary": "s",
                           "outputDigest": "sha:2"})
    assert step.action_kind == "edit"
    assert step.output_digest == "sha:2"


def test_cli_reload_keeps_the_grounded_outcome_signals(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(_full_episode().to_dict()) + "\n")
    [reloaded] = _episodes_from_jsonl(path)
    assert reloaded.outcome.cost_usd == 0.42
    assert reloaded.outcome.tool_calls == 9
    assert reloaded.outcome.files_written == ["a.py"]
    assert reloaded.labels.grounding_ratio == 0.75
    assert reloaded.steps[0].output_digest == "sha:1"


def test_mix_reload_keeps_grounded_fields_and_relabels_the_source(tmp_path):
    episode = _episode_from_traceotter_row(_full_episode().to_dict(), tmp_path / "e.jsonl")
    assert episode.source == "local"
    assert episode.outcome.cost_usd == 0.42
    assert episode.labels.grounding_ratio == 0.75
