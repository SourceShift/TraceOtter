"""Outputs nobody named a path for do not land in the caller's directory, and
re-running an evaluation or a training dry run without git is safe."""

from __future__ import annotations

import importlib
import json
import subprocess

from traceotter import io as tio
from traceotter.eval import run_eval
from traceotter.models import Episode, Outcome


def test_default_state_dirs_are_absolute_and_overridable(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEOTTER_STATE_DIR", str(tmp_path / "state"))
    from traceotter import llm, onpolicy
    try:
        assert importlib.reload(llm).DEFAULT_CACHE_DIR == tmp_path / "state" / "llm-cache"
        assert importlib.reload(onpolicy).DEFAULT_OUT_DIR == tmp_path / "state" / "onpolicy"
        monkeypatch.delenv("TRACEOTTER_STATE_DIR")
        assert importlib.reload(llm).DEFAULT_CACHE_DIR.is_absolute()
    finally:
        monkeypatch.delenv("TRACEOTTER_STATE_DIR", raising=False)
        importlib.reload(llm)
        importlib.reload(onpolicy)


def test_no_git_binary_means_no_commit_not_a_crash(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", missing)
    assert tio.code_commit() is None


def test_rerunning_the_same_evaluation_adds_no_history_row(tmp_path):
    episode = Episode(episode_id="e1", source="claude_jsonl", source_path="s", cwd="/w", repo="app",
                      user_goal="Fix parser", task_type="bug_fix", scope="unknown", steps=[],
                      outcome=Outcome(status="completed"))
    predictions = tmp_path / "pred.jsonl"
    predictions.write_text(json.dumps({"episodeId": "e1", "route": "direct_edit"}) + "\n")
    for _ in range(2):
        run_eval([episode], predictions, tmp_path / "eval")
    history = tmp_path / "eval" / "regression_history.jsonl"
    assert len(history.read_text().splitlines()) == 1
    predictions.write_text(json.dumps({"episodeId": "e1", "route": "worktree"}) + "\n")
    run_eval([episode], predictions, tmp_path / "eval")
    assert len(history.read_text().splitlines()) == 2


def test_a_training_run_is_recorded_next_to_its_dataset(tmp_path, monkeypatch):
    from traceotter.train import _write_run_metadata
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "data"
    dataset.mkdir()
    config = dataset / "llamafactory_sft.yaml"
    config.write_text("output_dir: saves/x\n")
    fields = {"model_name_or_path": "m", "template": "t", "cutoff_len": 1, "output_dir": "saves/x"}
    run_dir = _write_run_metadata(dataset, config, fields, ["llamafactory-cli"], True, None)
    assert run_dir.parent == dataset / "runs"
    assert not (tmp_path / ".traceotter").exists()
