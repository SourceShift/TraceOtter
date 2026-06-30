"""Teacher-gradable target exports for richer distillation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .io import write_json
from .llm import polish_target
from .models import Episode, Step


SUPPORTED_TARGETS = ("route", "tool", "verification", "recovery", "review")
TARGET_FILENAMES = {
    "route": "route_sft.json",
    "tool": "tool_sft.json",
    "verification": "verification_sft.json",
    "recovery": "recovery_sft.json",
    "review": "review_sft.json",
}


def export_targets(
    episodes: list[Episode],
    out_dir: Path,
    targets: Iterable[str] | None = None,
    teacher_cmd: str | None = None,
) -> dict[str, object]:
    selected = _selected_targets(targets)
    out_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    counts: dict[str, int] = {}
    for target in selected:
        rows = [
            _row_for(target, episode, teacher_cmd=teacher_cmd)
            for episode in episodes
            if _include_episode(target, episode)
        ]
        path = out_dir / TARGET_FILENAMES[target]
        write_json(path, rows)
        files[target] = str(path)
        counts[target] = len(rows)

    info = {
        "targets": selected,
        "files": {target: Path(path).name for target, path in files.items()},
        "counts": counts,
        "totalExamples": sum(counts.values()),
        "sourceEpisodes": len(episodes),
    }
    info_path = out_dir / "dataset_info.json"
    write_json(info_path, info)
    return {"targets": selected, "files": files, "counts": counts, "dataset_info": str(info_path)}


def _selected_targets(targets: Iterable[str] | None) -> list[str]:
    selected = list(SUPPORTED_TARGETS if targets is None else targets)
    unknown = sorted({target for target in selected if target not in SUPPORTED_TARGETS})
    if unknown:
        raise ValueError(f"Unknown target(s): {', '.join(unknown)}")
    return selected


def _include_episode(target: str, episode: Episode) -> bool:
    if target == "recovery":
        return not _imitable_completed(episode)
    return _imitable_completed(episode)


def _imitable_completed(episode: Episode) -> bool:
    return episode.outcome.status == "completed" and episode.labels.should_imitate


def _row_for(target: str, episode: Episode, *, teacher_cmd: str | None = None) -> dict[str, object]:
    expected_label, draft_output = _expected(target, episode)
    expected_output = polish_target(episode, draft_output, teacher_cmd=teacher_cmd).output
    return {
        "target": target,
        "instruction": _instruction(target),
        "input": _input_for(target, episode),
        "expectedOutput": expected_output,
        "expectedLabel": expected_label,
        "provenance": _provenance(episode),
        "qualityLabels": _quality_labels(episode, target),
    }


def _instruction(target: str) -> str:
    return {
        "route": "Choose the best route for this coding-agent task.",
        "tool": "Choose the next useful tool or command family from the trace context.",
        "verification": "Choose focused verification for the task and observed changes.",
        "recovery": "Identify whether the trace should be imitated and propose recovery.",
        "review": "Review the trace for regressions, missing checks, and residual risk.",
    }[target]


def _input_for(target: str, episode: Episode) -> str:
    steps = "\n".join(_format_step(step) for step in episode.steps[:12]) or "- no steps recorded"
    tests = "\n".join(f"- {cmd}" for cmd in episode.outcome.tests_run) or "- no tests recorded"
    return (
        f"repo: {episode.repo}\n"
        f"cwd: {episode.cwd}\n"
        f"goal: {episode.user_goal}\n"
        f"task_type: {episode.task_type}\n"
        f"outcome_status: {episode.outcome.status}\n"
        f"observed_steps:\n{steps}\n"
        f"tests_run:\n{tests}\n"
        f"target: {target}"
    )


def _expected(target: str, episode: Episode) -> tuple[str, str]:
    if target == "route":
        label = _route_label(episode)
        return label, f"route: {label}"
    if target == "tool":
        commands = [step.command for step in episode.steps if step.command]
        label = _last_action_kind(episode, {"search", "read", "edit", "test"})
        rendered = "\n".join(f"- {cmd}" for cmd in commands[:5]) or f"- {label}"
        return label, f"tool_choice:\n{rendered}"
    if target == "verification":
        label = "verified" if episode.outcome.tests_run else "needs_verification"
        tests = "\n".join(f"- {cmd}" for cmd in episode.outcome.tests_run) or "- add focused verification before claiming completion"
        return label, f"verification_plan:\n{tests}"
    if target == "review":
        label = "approve" if episode.outcome.tests_passed and not episode.outcome.residual_risk else "needs_review"
        risks = "\n".join(f"- {risk}" for risk in episode.outcome.residual_risk) or "- no residual risk recorded"
        return label, f"review_label: {label}\nresidual_risk:\n{risks}"
    label = "negative" if episode.outcome.status in {"failed", "crash", "error", "aborted"} else "recovery"
    failures = "\n".join(f"- {mode}" for mode in episode.labels.failure_modes) or f"- outcome status: {episode.outcome.status}"
    return label, f"do_not_imitate: true\nrecovery_label: {label}\nreasons:\n{failures}"


def _provenance(episode: Episode) -> dict[str, object]:
    return {
        "episodeId": episode.episode_id,
        "source": episode.source,
        "sourcePath": episode.source_path,
        "repo": episode.repo,
        "cwd": episode.cwd,
        "startedAt": episode.started_at,
        "endedAt": episode.ended_at,
    }


def _quality_labels(episode: Episode, target: str) -> dict[str, object]:
    return {
        "target": target,
        "exampleKind": "imitation" if _imitable_completed(episode) else "recovery_negative",
        "outcomeStatus": episode.outcome.status,
        "shouldImitate": episode.labels.should_imitate,
        "processScore": episode.labels.process_score,
        "costEfficiencyScore": episode.labels.cost_efficiency_score,
        "testsPassed": episode.outcome.tests_passed,
        "riskClass": episode.risk_class,
        "failureModes": episode.labels.failure_modes,
    }


def _format_step(step: Step) -> str:
    command = f" command={step.command}" if step.command else ""
    return f"{step.index}. {step.action_kind}: {step.summary[:240]}{command}"


def _route_label(episode: Episode) -> str:
    # Only emit labels from the evaluator's canonical route set so exported
    # targets and `traceotter eval` never disagree.
    if episode.scope == "worktree" or "worktree" in episode.user_goal.lower():
        return "worktree"
    if "orchestration" in episode.user_goal.lower() or "mini-ork" in episode.user_goal.lower():
        return "orchestration"
    if episode.task_type in {"review", "analysis", "docs", "documentation"}:
        return "docs_or_review"
    if episode.risk_class == "high":
        return "ask_for_context"
    if any(step.action_kind in {"edit", "patch"} for step in episode.steps):
        return "direct_edit"
    return "direct_edit" if episode.task_type in {"bug_fix", "training"} else "docs_or_review"


def _last_action_kind(episode: Episode, kinds: set[str]) -> str:
    for step in reversed(episode.steps):
        if step.action_kind in kinds:
            return step.action_kind
    return "read"
