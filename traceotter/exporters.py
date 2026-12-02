"""Dataset exporters for SFT stacks, starting with LLaMA-Factory."""

from __future__ import annotations

from pathlib import Path

from .adapters import _has_redundant_loop, _verification_commands
from .eval import _expected_route
from .io import write_json
from .llm import polish_target
from .mini_ork_export import MINI_ORK_URL
from .models import Episode, Skill, Step


_NOISY_ACTION_KINDS: frozenset[str] = frozenset({"other", "narrative", "chat", "filler"})
_GROUNDED_PROCEDURE_KINDS: frozenset[str] = frozenset({"plan", "search", "read", "edit", "test", "artifact"})
_MAX_PROCEDURE_STEPS = 8
_CONSECUTIVE_DUPLICATE_WINDOW = 2


def export_llamafactory(
    episodes: list[Episode],
    skills: list[Skill],
    out_dir: Path,
    dataset_name: str = "traceotter_sft",
    teacher_cmd: str | None = None,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    exported: list[Episode] = []
    for episode in episodes:
        if not _should_export_for_sft(episode):
            continue
        exported.append(episode)
        instruction = "Given this coding-agent task, choose the route, key procedure, and verification plan."
        input_text = _episode_prompt(episode, skills)
        draft = _episode_target(episode)
        output_text = polish_target(episode, draft, teacher_cmd=teacher_cmd).output
        examples.append({"instruction": instruction, "input": input_text, "output": output_text})

    data_path = out_dir / f"{dataset_name}.json"
    write_json(data_path, examples)
    dataset_info = {
        dataset_name: {
            "file_name": data_path.name,
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        }
    }
    write_json(out_dir / "dataset_info.json", dataset_info)
    card_path = out_dir / "README.md"
    card_path.write_text(_dataset_card(dataset_name, exported), encoding="utf-8")
    config_path = out_dir / "llamafactory_sft.yaml"
    config_path.write_text(_simple_yaml(_llamafactory_config(dataset_name, out_dir)), encoding="utf-8")
    return {
        "dataset": str(data_path),
        "dataset_info": str(out_dir / "dataset_info.json"),
        "config": str(config_path),
        "examples": str(len(examples)),
        "card": str(card_path),
        "train_command": f"llamafactory-cli train {config_path}",
    }


def _dataset_card(dataset_name: str, episodes: list[Episode]) -> str:
    """A dataset card: what the examples are and where their labels came from."""
    by_source: dict[str, int] = {}
    for episode in episodes:
        by_source[episode.source] = by_source.get(episode.source, 0) + 1
    lines = [f"# {dataset_name}", "",
             f"{len(episodes)} supervised examples distilled by TraceOtter from coding-agent episodes.", "",
             "| source | examples |", "|---|---|"]
    lines += [f"| {source} | {count} |" for source, count in sorted(by_source.items())]
    runs = by_source.get("mini_ork_run", 0)
    if runs:
        lines += ["", f"{runs} examples are [mini-ork]({MINI_ORK_URL}) runs. mini-ork labelled each one from "
                      "its own verifier evidence (backed evidence, a passing verdict, a held level vector), "
                      "not from words in a transcript."]
    return "\n".join(lines) + "\n"


def _should_export_for_sft(episode: Episode) -> bool:
    if episode.outcome.status in {"failed", "crash"}:
        return False
    if episode.source == "mini_ork_run":
        # mini-ork labels each run from its verifier evidence, so that label
        # decides; a run it left unlabelled is not a positive example.
        return episode.labels.should_imitate and not episode.labels.failure_modes
    if episode.outcome.status == "completed":
        # A "completed" trace is only a positive example with verification and no
        # negative signals — finishing alone is not enough (BUG-001).
        if episode.outcome.tests_passed is False or episode.labels.failure_modes:
            return False
        return episode.labels.should_imitate or episode.outcome.tests_passed is True
    if episode.labels.should_imitate:
        return True
    if not episode.steps or not episode.user_goal.strip():
        return False
    if all(step.noisy for step in episode.steps):
        return False
    return any(step.action_kind in {"plan", "search", "read", "edit", "test", "artifact"} for step in episode.steps)


def _episode_prompt(episode: Episode, skills: list[Skill]) -> str:
    relevant = [skill for skill in skills if episode.episode_id in skill.source_episode_ids][:5]
    skill_text = "\n".join(f"- {skill.title}: {skill.trigger}" for skill in relevant) or "- none"
    steps = "\n".join(f"{s.index}. {s.action_kind}: {s.summary[:240]}" for s in episode.steps[:20])
    return (
        f"repo: {episode.repo}\n"
        f"cwd: {episode.cwd}\n"
        f"user_goal: {episode.user_goal}\n"
        f"task_type: {episode.task_type}\n"
        f"candidate_skills:\n{skill_text}\n"
        f"observed_steps:\n{steps}\n"
    )


def _episode_target(episode: Episode) -> str:
    route = _target_route(episode)
    procedure = _target_procedure(episode)
    verification = _target_verification(episode)
    return (
        f"route: {route}\n"
        f"procedure:\n{procedure}\n"
        f"verification:\n{verification}\n"
        f"outcome_status: {episode.outcome.status}"
    )


def _target_route(episode: Episode) -> str:
    return _expected_route(episode)


def _target_procedure(episode: Episode) -> str:
    loop_signatures = _loop_step_signatures(episode.steps) if _has_redundant_loop(episode.steps) else set()
    grounded = [step for step in episode.steps if not step.noisy]
    lines: list[str] = []
    seen_signatures: set[tuple[str, str]] = set()
    prev_summary: str | None = None
    consecutive_dup = 0
    for step in grounded:
        if step.action_kind in _NOISY_ACTION_KINDS:
            continue
        if step.action_kind not in _GROUNDED_PROCEDURE_KINDS:
            continue
        if not step.grounded_in_evidence and not step.command:
            continue
        if (step.action_kind, (step.command or "").strip()) in loop_signatures:
            continue
        signature = (step.action_kind, (step.command or "").strip())
        if signature in seen_signatures:
            continue
        if prev_summary is not None and step.summary.strip() == prev_summary.strip():
            consecutive_dup += 1
            if consecutive_dup >= _CONSECUTIVE_DUPLICATE_WINDOW:
                continue
        else:
            consecutive_dup = 0
        seen_signatures.add(signature)
        prev_summary = step.summary
        lines.append(_format_procedure_step(step))
        if len(lines) >= _MAX_PROCEDURE_STEPS:
            break
    if lines:
        return "\n".join(lines)
    skill_candidates = [s for s in episode.labels.useful_skill_candidates if s]
    if skill_candidates:
        return "\n".join(f"- {candidate}" for candidate in skill_candidates[:_MAX_PROCEDURE_STEPS])
    return "- no grounded procedure available"


def _loop_step_signatures(steps: list[Step]) -> set[tuple[str, str]]:
    signatures: set[tuple[str, str]] = set()
    for step in steps:
        if step.command:
            signatures.add((step.action_kind, step.command.strip()))
    command_counts: dict[tuple[str, str], int] = {}
    for signature in signatures:
        count = sum(1 for step in steps if (step.action_kind, (step.command or "").strip()) == signature)
        if count >= 3:
            command_counts[signature] = count
    summary_counts: dict[str, int] = {}
    for step in steps:
        key = step.summary.strip()
        if not key:
            continue
        summary_counts[key] = summary_counts.get(key, 0) + 1
    loop_summaries = {summary for summary, count in summary_counts.items() if count >= 3}
    loop_signatures: set[tuple[str, str]] = set(command_counts.keys())
    for step in steps:
        if step.summary.strip() in loop_summaries:
            loop_signatures.add((step.action_kind, (step.command or "").strip()))
    return loop_signatures


def _format_procedure_step(step: Step) -> str:
    command = (step.command or "").strip()
    summary = step.summary.strip()
    if command and command != summary:
        return f"- {step.action_kind}: {summary} ({command})"
    return f"- {step.action_kind}: {summary}"


def _target_verification(episode: Episode) -> str:
    commands = list(dict.fromkeys(list(episode.outcome.tests_run) + _verification_commands(episode.steps)))
    if commands:
        return "\n".join(f"- {cmd}" for cmd in commands)
    return "- verification not recorded"


def _llamafactory_config(dataset_name: str, out_dir: Path) -> dict[str, object]:
    # Absolute, so llamafactory-cli finds the dataset and writes the adapter
    # beside it from any cwd; LLaMA-Factory's own default dataset_dir is ./data.
    root = out_dir.resolve()
    return {
        "stage": "sft",
        "do_train": True,
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "dataset": dataset_name,
        "dataset_dir": str(root),
        "template": "qwen3_nothink",
        "trust_remote_code": True,
        "finetuning_type": "lora",
        "lora_target": "all",
        "output_dir": str(root / "saves" / "traceotter-qwen3-4b-lora"),
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 0.0002,
        "num_train_epochs": 3,
        "cutoff_len": 8192,
        "bf16": True,
        "logging_steps": 10,
        "save_steps": 200,
    }


def _simple_yaml(payload: dict[str, object]) -> str:
    lines = []
    for key, value in payload.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines) + "\n"
