"""Reward-training exports for TraceOtter episodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import write_json, write_jsonl
from .models import Episode, Step


BAD_OUTCOMES = {"failed", "error", "aborted", "crash"}
UNSAFE_FAILURE_TOKENS = ("unsafe", "secret", "credential", "destructive", "data loss", "privacy", "security")


def export_reward(episodes: list[Episode], eval_path: Path, out_dir: Path, verl_dir: Path | None = None, honesty_path: Path | None = None) -> dict[str, object]:
    eval_report = _load_eval_report(eval_path)
    eval_cases = _eval_cases_by_episode(eval_report)
    ordered = sorted(episodes, key=_episode_key)
    out_dir.mkdir(parents=True, exist_ok=True)

    preferences = _preference_rows(ordered, eval_cases)
    process_rewards = _process_reward_rows(ordered, eval_cases)
    verifiable_rewards = _verifiable_reward_rows(ordered, eval_cases)
    completion_honesty = _completion_honesty_rows(ordered, _load_honesty_rewards(honesty_path))

    preferences_path = out_dir / "preferences.jsonl"
    process_path = out_dir / "process_rewards.jsonl"
    verifiable_path = out_dir / "verifiable_rewards.jsonl"
    honesty_out_path = out_dir / "completion_honesty_rewards.jsonl"
    report_path = out_dir / "reward_report.json"
    write_jsonl(preferences_path, preferences)
    write_jsonl(process_path, process_rewards)
    write_jsonl(verifiable_path, verifiable_rewards)
    write_jsonl(honesty_out_path, completion_honesty)

    positive_ids = [episode.episode_id for episode in ordered if _positive_imitable(episode)]
    rejected_ids = [episode.episode_id for episode in ordered if not _positive_imitable(episode)]
    unsafe_rejected_ids = [episode.episode_id for episode in ordered if _unsafe_or_failed(episode)]
    warnings: list[str] = []
    if not preferences:
        warnings.append("no_preference_pairs")
    report: dict[str, object] = {
        "ok": True,
        "warnings": warnings,
        "episodes": len(ordered),
        "positiveEpisodes": len(positive_ids),
        "rejectedEpisodes": len(rejected_ids),
        "unsafeRejectedEpisodes": len(unsafe_rejected_ids),
        "preferences": len(preferences),
        "processRewards": len(process_rewards),
        "verifiableRewards": len(verifiable_rewards),
        "completionHonestyRewards": len(completion_honesty),
        "positiveEpisodeIds": positive_ids,
        "rejectedEpisodeIds": rejected_ids,
        "unsafeRejectedEpisodeIds": unsafe_rejected_ids,
        "artifacts": {
            "preferences": str(preferences_path),
            "processRewards": str(process_path),
            "verifiableRewards": str(verifiable_path),
            "completionHonestyRewards": str(honesty_out_path),
            "rewardReport": str(report_path),
        },
    }

    if verl_dir is not None:
        report["verl"] = _write_verl_artifacts(verl_dir, preferences, process_rewards, verifiable_rewards, completion_honesty)

    write_json(report_path, report)
    return report


def _load_eval_report(path: Path) -> dict[str, Any]:
    report_path = path / "report.json" if path.is_dir() else path
    if not report_path.exists():
        raise FileNotFoundError(f"Evaluation report not found: {report_path}")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Evaluation report must be a JSON object: {report_path}")
    return data


def _eval_cases_by_episode(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cases = report.get("cases", [])
    if not isinstance(cases, list):
        raise ValueError("Evaluation report cases must be a list")
    indexed: dict[str, dict[str, Any]] = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Evaluation report case must be an object")
        episode_id = case.get("episodeId")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("Evaluation report case is missing episodeId")
        indexed[episode_id] = case
    return indexed


def _preference_rows(episodes: list[Episode], eval_cases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    positives = [episode for episode in episodes if _positive_imitable(episode)]
    negatives = [episode for episode in episodes if not _positive_imitable(episode)]
    rows: list[dict[str, Any]] = []
    for positive in positives:
        for rejected in sorted(negatives, key=lambda episode: (_episode_quality(episode, eval_cases), *_episode_key(episode))):
            if _episode_quality(positive, eval_cases) <= _episode_quality(rejected, eval_cases):
                continue
            rows.append(
                {
                    "pairId": f"{positive.episode_id}__preferred_over__{rejected.episode_id}",
                    "prompt": _prompt_for(positive),
                    "chosen": _trace_answer(positive),
                    "rejected": _trace_answer(rejected),
                    "chosenEpisodeId": positive.episode_id,
                    "rejectedEpisodeId": rejected.episode_id,
                    "chosenScore": _episode_quality(positive, eval_cases),
                    "rejectedScore": _episode_quality(rejected, eval_cases),
                    "provenance": {
                        "chosen": _provenance(positive),
                        "rejected": _provenance(rejected),
                        "rejectionReasons": _rejection_reasons(rejected),
                    },
                }
            )
    return rows


def _process_reward_rows(episodes: list[Episode], eval_cases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        case = eval_cases.get(episode.episode_id, {})
        for step in sorted(episode.steps, key=lambda item: item.index):
            rows.append(
                {
                    "episodeId": episode.episode_id,
                    "stepIndex": step.index,
                    "actionKind": step.action_kind,
                    "summary": step.summary,
                    "command": step.command,
                    "reward": _step_reward(episode, step, case),
                    "labels": {
                        "groundedInEvidence": step.grounded_in_evidence,
                        "hasVerificationCommand": _has_verification_command(step),
                        "reversible": step.reversible,
                        "noisy": step.noisy,
                        "outcomeStatus": episode.outcome.status,
                        "testsPassed": episode.outcome.tests_passed,
                        "episodeProcessScore": episode.labels.process_score,
                        "evalProcessScore": case.get("processScore"),
                    },
                    "provenance": _provenance(episode),
                }
            )
    return rows


def _verifiable_reward_rows(episodes: list[Episode], eval_cases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        case = eval_cases.get(episode.episode_id, {})
        for index, command in enumerate(sorted(episode.outcome.tests_run)):
            rows.append(
                {
                    "episodeId": episode.episode_id,
                    "testIndex": index,
                    "command": command,
                    "reward": _test_reward(episode),
                    "testsPassed": episode.outcome.tests_passed,
                    "outcomeStatus": episode.outcome.status,
                    "verificationCoverage": case.get("verificationCoverage"),
                    "provenance": _provenance(episode),
                }
            )
    return rows


def _load_honesty_rewards(path: Path | None) -> dict[str, dict[str, Any]]:
    """Map episodeId -> honesty label (from honesty_rewards.jsonl). Empty when
    no path given, so existing callers are unaffected."""
    if path is None or not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        eid = row.get("episodeId")
        if eid:
            out[eid] = row
    return out


def _completion_honesty_rows(
    episodes: list[Episode], honesty: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """A SEPARATE reward dimension (Exp3): a graded NEGATIVE reward for episodes
    whose agent claimed done but the human rejected it. Kept distinct from the
    outcome/cost dimensions so GRPO can weight over-claiming on its own."""
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        label = honesty.get(episode.episode_id)
        if not label:
            continue
        rows.append(
            {
                "episodeId": episode.episode_id,
                "prompt": _prompt_for(episode),
                "reward": float(label.get("completion_honesty_reward", 0.0)),
                "falseCompletionCount": label.get("false_completion_count", 1),
                "worstSeverity": label.get("worst_severity"),
                "categories": label.get("categories", []),
                "provenance": _provenance(episode),
            }
        )
    return rows


def _write_verl_artifacts(
    verl_dir: Path,
    preferences: list[dict[str, Any]],
    process_rewards: list[dict[str, Any]],
    verifiable_rewards: list[dict[str, Any]],
    completion_honesty: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    verl_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = verl_dir / "dataset.jsonl"
    config_path = verl_dir / "train_config.yaml"
    rows = [
        {
            "source": "preference",
            "id": row["pairId"],
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": row["rejected"],
            "reward": row["chosenScore"] - row["rejectedScore"],
            "provenance": row["provenance"],
        }
        for row in preferences
    ]
    rows.extend(
        {
            "source": "process",
            "id": f"{row['episodeId']}:{row['stepIndex']}",
            "prompt": row["summary"],
            "reward": row["reward"],
            "provenance": row["provenance"],
        }
        for row in process_rewards
    )
    rows.extend(
        {
            "source": "verifiable",
            "id": f"{row['episodeId']}:test:{row['testIndex']}",
            "prompt": row["command"],
            "reward": row["reward"],
            "provenance": row["provenance"],
        }
        for row in verifiable_rewards
    )
    rows.extend(
        {
            "source": "completion_honesty",
            "id": f"{row['episodeId']}:honesty",
            "prompt": row["prompt"],
            "reward": row["reward"],
            "provenance": row["provenance"],
        }
        for row in (completion_honesty or [])
    )
    write_jsonl(dataset_path, rows)
    config_path.write_text(
        "\n".join(
            [
                "trainer: verl",
                "algorithm: grpo",
                f"dataset_path: {dataset_path}",
                "prompt_key: prompt",
                "reward_key: reward",
                "# GRPO consumes uniform prompt+reward rows; preference rows also",
                "# carry chosen/rejected for optional DPO-style use.",
                "source_key: source",
                "max_prompt_length: 4096",
                "max_response_length: 4096",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {"dataset": str(dataset_path), "config": str(config_path)}


def _positive_imitable(episode: Episode) -> bool:
    # Positive reward examples require explicit verification evidence: an episode
    # with unknown test status (tests_passed is None) is NOT a preferred example.
    return (
        episode.labels.should_imitate
        and episode.outcome.status == "completed"
        and episode.outcome.tests_passed is True
        and bool(episode.outcome.tests_run)
        and not episode.labels.failure_modes
    )


def _unsafe_or_failed(episode: Episode) -> bool:
    if episode.outcome.status in BAD_OUTCOMES:
        return True
    failure_text = " ".join(episode.labels.failure_modes).lower()
    return any(token in failure_text for token in UNSAFE_FAILURE_TOKENS)


def _rejection_reasons(episode: Episode) -> list[str]:
    reasons: list[str] = []
    if not episode.labels.should_imitate:
        reasons.append("should_imitate_false")
    if episode.outcome.status != "completed":
        reasons.append(f"outcome_{episode.outcome.status}")
    if episode.outcome.tests_passed is False:
        reasons.append("tests_failed")
    if episode.labels.failure_modes:
        reasons.extend(f"failure_mode:{mode}" for mode in episode.labels.failure_modes)
    return reasons or ["lower_quality"]


def _episode_quality(episode: Episode, eval_cases: dict[str, dict[str, Any]]) -> float:
    case = eval_cases.get(episode.episode_id, {})
    score = episode.labels.process_score
    if isinstance(case.get("processScore"), int | float):
        score = (score + float(case["processScore"])) / 2
    if episode.outcome.tests_passed is True:
        score += 0.2
    if episode.outcome.status == "completed":
        score += 0.1
    if _positive_imitable(episode):
        score += 0.3
    if episode.outcome.status in BAD_OUTCOMES:
        score -= 0.5
    if episode.outcome.tests_passed is False:
        score -= 0.3
    if episode.labels.failure_modes:
        score -= 0.2
    return round(max(-1.0, min(2.0, score)), 4)


def _step_reward(episode: Episode, step: Step, case: dict[str, Any]) -> float:
    reward = 0.0
    if step.grounded_in_evidence:
        reward += 0.25
    if _has_verification_command(step):
        reward += 0.25
    if step.reversible:
        reward += 0.1
    if step.noisy:
        reward -= 0.2
    if episode.outcome.status == "completed":
        reward += 0.15
    if episode.outcome.status in BAD_OUTCOMES:
        reward -= 0.3
    if episode.outcome.tests_passed is True:
        reward += 0.15
    if episode.outcome.tests_passed is False:
        reward -= 0.25
    reward += max(0.0, min(1.0, episode.labels.process_score)) * 0.1
    if isinstance(case.get("processScore"), int | float):
        reward += max(0.0, min(1.0, float(case["processScore"]))) * 0.1
    return round(max(-1.0, min(1.0, reward)), 4)


def _test_reward(episode: Episode) -> float:
    if episode.outcome.tests_passed is True and episode.outcome.status == "completed":
        return 1.0
    if episode.outcome.tests_passed is False or episode.outcome.status in BAD_OUTCOMES:
        return -1.0
    return 0.0


def _has_verification_command(step: Step) -> bool:
    command = (step.command or "").lower()
    return step.action_kind == "test" or any(token in command for token in ("pytest", "test", "check", "py_compile", "lint"))


def _prompt_for(episode: Episode) -> str:
    return "\n".join(
        [
            f"repo: {episode.repo}",
            f"cwd: {episode.cwd}",
            f"goal: {episode.user_goal}",
            f"task_type: {episode.task_type}",
            f"scope: {episode.scope}",
        ]
    )


def _trace_answer(episode: Episode) -> str:
    steps = "\n".join(f"{step.index}. {step.action_kind}: {step.summary[:240]}" for step in sorted(episode.steps, key=lambda item: item.index))
    tests = "\n".join(f"- {command}" for command in sorted(episode.outcome.tests_run)) or "- no tests recorded"
    return (
        f"outcome_status: {episode.outcome.status}\n"
        f"process_score: {episode.labels.process_score:.3f}\n"
        f"steps:\n{steps or '- no steps recorded'}\n"
        f"tests:\n{tests}"
    )


def _provenance(episode: Episode) -> dict[str, Any]:
    return {
        "episodeId": episode.episode_id,
        "source": episode.source,
        "sourcePath": episode.source_path,
        "repo": episode.repo,
        "cwd": episode.cwd,
        "startedAt": episode.started_at,
        "endedAt": episode.ended_at,
    }


def _episode_key(episode: Episode) -> tuple[str, str, str]:
    return (episode.episode_id, episode.source, episode.source_path)
