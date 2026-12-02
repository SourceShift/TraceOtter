"""mini-ork runs without transcripts still yield steps, SFT examples and skills."""

from __future__ import annotations

import json

from traceotter.exporters import _should_export_for_sft
from traceotter.mini_ork_export import EXPORT_SCHEMA, parse_mini_ork_export
from traceotter.pipeline import run_pipeline
from traceotter.skills import consolidate_skills


def _node(node_type, status="success"):
    return {"node_id": None, "node_type": node_type, "lane": "", "status": status,
            "reward_g": 1.0, "reward_source": "verifier@v1", "process_reward": None, "transcript": []}


def _record(run_id, *, imitate=True, goal="Add a settle window to the reflect schedule"):
    return {
        "schema": EXPORT_SCHEMA, "run_id": run_id, "recipe": "framework-edit",
        "task_class": "framework_edit", "status": "published", "verdict": "APPROVE",
        "goal": goal, "target_repo": "mini-ork", "evidence": "backed" if imitate else "unknown",
        "run_verdict": {"verdict": "pass" if imitate else "", "levels": {}, "levels_ok": imitate},
        "verifiers": [{"name": "test", "verdict": "pass"}, {"name": "static-check", "verdict": "pass"}],
        "nodes": [_node("classifier"), _node("planner"), _node("implementer"),
                  _node("reviewer"), _node("verifier"), {"node_type": None, "transcript": []}],
        "diff": "--- a/mini_ork/reflect.py\n+++ b/mini_ork/reflect.py\n@@\n-x\n+y\n",
        "label": {"imitate": imitate, "negative": False, "reason": ""},
    }


def _export(path, *records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_nodes_without_transcripts_become_grounded_steps(tmp_path):
    [episode] = parse_mini_ork_export(_export(tmp_path / "e.jsonl", _record("r1")))
    assert [(s.actor, s.action_kind) for s in episode.steps] == [
        ("classifier", "plan"), ("planner", "plan"), ("implementer", "edit"),
        ("reviewer", "read"), ("verifier", "test")]
    assert episode.steps[2].files == ["mini_ork/reflect.py"]
    assert "static-check pass" in episode.steps[4].summary
    assert all(s.grounded_in_evidence and not s.noisy for s in episode.steps)


def test_a_verified_run_without_transcripts_reaches_the_sft_dataset(tmp_path):
    export = _export(tmp_path / "e.jsonl", _record("r1"), _record("r2", imitate=False, goal="another task"))
    report = run_pipeline([export], tmp_path / "out")
    data = json.loads((tmp_path / "out" / "llamafactory" / "traceotter_sft.json").read_text())
    assert report["llamafactory"]["examples"] == "1"  # the unlabelled run is not a positive
    assert "edit: implementer success" in data[0]["output"]


def test_an_unlabelled_mini_ork_run_is_not_a_positive_example(tmp_path):
    [episode] = parse_mini_ork_export(_export(tmp_path / "e.jsonl", _record("r1", imitate=False)))
    assert episode.outcome.status == "partial"
    assert _should_export_for_sft(episode) is False


def test_mini_ork_runs_feed_skill_mining(tmp_path):
    episodes = parse_mini_ork_export(_export(tmp_path / "e.jsonl", _record("r1"), _record("r2", goal="other")))
    assert "recipe:framework-edit" in episodes[0].labels.useful_skill_candidates
    titles = {s.title for s in consolidate_skills(episodes)}
    assert "recipe:framework-edit" in titles and "edit+read" in titles


def _probe(run_id, *, marked):
    record = _record(run_id, goal="probe task")
    record["recipe"] = "code-fix__probe_19631_0"
    if marked:
        record["probe"] = {"base_recipe": "code-fix"}
    return record


def test_probe_arms_are_neither_imitated_nor_mined(tmp_path):
    export = _export(tmp_path / "e.jsonl", _probe("p1", marked=True), _probe("p2", marked=False),
                     _probe("p3", marked=False))
    episodes = parse_mini_ork_export(export)
    assert all(not e.labels.should_imitate and not e.labels.useful_skill_candidates for e in episodes)
    assert {e.artifacts[0]["baseRecipe"] for e in episodes} == {"code-fix"}
    assert consolidate_skills(episodes) == []
