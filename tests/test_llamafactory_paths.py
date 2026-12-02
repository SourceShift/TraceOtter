"""The exported LLaMA-Factory config works from any directory."""

from __future__ import annotations

from pathlib import Path

from traceotter.exporters import export_llamafactory
from traceotter.models import Episode, Labels, Outcome, Step


def test_the_config_names_absolute_dataset_and_adapter_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    episode = Episode(episode_id="e", source="claude_jsonl", source_path="s", cwd="/w", repo="app",
                      user_goal="Fix parser", task_type="bug_fix", scope="unknown",
                      steps=[Step(index=0, actor="tool", action_kind="test", summary="pytest -q",
                                  command="pytest -q", grounded_in_evidence=True)],
                      outcome=Outcome(status="completed", tests_run=["pytest -q"], tests_passed=True),
                      labels=Labels(should_imitate=True))
    result = export_llamafactory([episode], [], Path("rel") / "lf")
    config = dict(line.split(": ", 1) for line in open(result["config"]).read().splitlines())
    root = tmp_path / "rel" / "lf"
    assert config["dataset_dir"] == str(root.resolve())
    assert config["output_dir"] == str((root / "saves" / "traceotter-qwen3-4b-lora").resolve())
    assert (root / "dataset_info.json").exists()
