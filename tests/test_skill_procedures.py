"""Skills carry the procedure their episodes show, and chat n-grams are not skills."""

from __future__ import annotations

import json
import subprocess
import sys

from traceotter.adapters import _candidate_skill_lines
from traceotter.models import Episode, Labels, Outcome, Step
from traceotter.skills import consolidate_skills


def _ep(eid, candidates, steps=()):
    return Episode(episode_id=eid, source="claude_jsonl", source_path=eid, cwd="/w", repo="app",
                   user_goal="g", task_type="bug_fix", scope="unknown", steps=list(steps),
                   outcome=Outcome(status="completed"), labels=Labels(useful_skill_candidates=candidates))


def _step(i, kind, command=None, actor="tool"):
    return Step(index=i, actor=actor, action_kind=kind, summary=command or kind, command=command)


def test_repeats_and_chat_pairs_are_not_candidates():
    lines = _candidate_skill_lines([_step(0, "edit"), _step(1, "edit"), _step(2, "message"),
                                    _step(3, "search"), _step(4, "edit")])
    assert "edit+edit" not in lines and "edit+message" not in lines and "message+search" not in lines
    assert "search+edit" in lines


def test_a_verification_skill_names_the_command_its_episodes_ran():
    steps = [_step(0, "test", "pytest -q tests/unit")]
    [skill] = consolidate_skills([_ep("a", ["cmd:pytest"], steps), _ep("b", ["cmd:pytest"], steps)])
    assert "`pytest -q tests/unit`" in skill.procedure[0]


def test_a_pattern_skill_spells_its_own_steps():
    [skill] = consolidate_skills([_ep("a", ["search+edit"]), _ep("b", ["search+edit"])])
    assert skill.procedure[:2] == ["Search the codebase for the code involved.", "Edit the files."]


def test_a_recipe_skill_gives_the_node_order():
    steps = [_step(0, "plan", actor="planner"), _step(1, "edit", actor="implementer"),
             _step(2, "test", actor="verifier")]
    [skill] = consolidate_skills([_ep("a", ["recipe:code-fix"], steps), _ep("b", ["recipe:code-fix"], steps)])
    assert skill.procedure[0] == "Route the task to the `code-fix` recipe."
    assert "`mini-ork run code-fix <kickoff.md>`" in skill.procedure[1]
    assert any("planner -> implementer -> verifier" in line for line in skill.procedure)


def test_the_cli_and_pipeline_agree_on_min_support(tmp_path):
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text(json.dumps(_ep("a", ["search+edit"]).to_dict()) + "\n")
    subprocess.run([sys.executable, "-m", "traceotter.cli", "--json", "consolidate", "--episodes", str(episodes),
                    "--out", str(tmp_path / "skills.json")], check=True, capture_output=True, text=True)
    assert json.loads((tmp_path / "skills.json").read_text()) == []  # one episode is not a pattern
