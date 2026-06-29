"""On-policy distillation prompt and config export."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .exporters import _should_export_for_sft
from .io import write_json, write_jsonl
from .models import Episode
from .redact import redact_text


DEFAULT_OUT_DIR = Path(".traceotter/onpolicy")
LOSS_TYPE = "reverse_kl"


def export_onpolicy(
    episodes: list[Episode],
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    student: str,
    teacher: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write OPD prompt, config, and metadata artifacts without launching training."""

    # OPD must honor the same quality gate as SFT: never build prompts from
    # failed, unsafe, or reviewed-and-rejected episodes.
    eligible = [ep for ep in episodes if ep.user_goal.strip() and _should_export_for_sft(ep)]
    records = [build_prompt_record(episode) for episode in eligible]
    if not records:
        raise ValueError("No eligible (imitable, non-failed) episodes were available for on-policy distillation")

    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = out_dir / "prompts.jsonl"
    config_path = out_dir / "opd_config.yaml"
    metadata_path = out_dir / "metadata.json"

    prompt_count = write_jsonl(prompts_path, records)
    config_path.write_text(
        _simple_yaml(
            {
                "trainer": "trl",
                "stage": "opd",
                "student_model": student,
                "teacher_model": teacher,
                "prompt_path": str(prompts_path),
                "loss_type": LOSS_TYPE,
                "kl_direction": "reverse",
                "dry_run": dry_run,
            }
        ),
        encoding="utf-8",
    )
    metadata = {
        "student": student,
        "teacher": teacher,
        "promptCount": prompt_count,
        "dryRun": dry_run,
        "lossType": LOSS_TYPE,
        "paths": {
            "prompts": str(prompts_path),
            "config": str(config_path),
            "metadata": str(metadata_path),
        },
        "gitCommit": _git_commit(),
    }
    write_json(metadata_path, metadata)
    return {
        "promptCount": prompt_count,
        "prompts": str(prompts_path),
        "config": str(config_path),
        "metadata": str(metadata_path),
        "student": student,
        "teacher": teacher,
        "dryRun": dry_run,
        "lossType": LOSS_TYPE,
    }


def build_prompt_record(episode: Episode) -> dict[str, Any]:
    safe_context = {
        "user_goal": redact_text(episode.user_goal, 1000),
        "repo": episode.repo,
        "cwd": redact_text(episode.cwd, 400),
        "task_type": episode.task_type,
        "scope": episode.scope,
        "risk_class": episode.risk_class,
        "source": episode.source,
    }
    provenance = {
        "episodeId": episode.episode_id,
        "source": episode.source,
        "sourcePath": episode.source_path,
        "startedAt": episode.started_at,
        "endedAt": episode.ended_at,
    }
    return {
        "prompt": _prompt_text(safe_context),
        "context": safe_context,
        "provenance": provenance,
    }


def _prompt_text(context: dict[str, str]) -> str:
    return (
        "You are continuing a coding-agent task. Use only the safe task context below; "
        "do not assume any hidden assistant answer or prior implementation.\n\n"
        f"user_goal: {context['user_goal']}\n"
        f"repo: {context['repo']}\n"
        f"cwd: {context['cwd']}\n"
        f"task_type: {context['task_type']}\n"
        f"scope: {context['scope']}\n"
        f"risk_class: {context['risk_class']}\n"
        f"source: {context['source']}\n"
    )


def _simple_yaml(payload: dict[str, object]) -> str:
    lines = []
    for key, value in payload.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines) + "\n"


def _git_commit() -> str | None:
    if not Path(".git").exists():
        return None
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip()
