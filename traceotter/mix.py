"""Mix local TraceOtter episodes with public coding-agent traces."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .exporters import _should_export_for_sft, export_llamafactory
from .io import read_jsonl, write_json, write_jsonl
from .models import Episode, Labels, Outcome, Step


PUBLIC_SUFFIXES = {".json", ".jsonl"}


def run_mix(local: Path, adp: list[Path], open_swe: list[Path], local_weight: float, out_dir: Path) -> dict[str, object]:
    weight = validate_local_weight(local_weight)
    episodes, skipped = collect_episodes(local, adp, open_swe)
    unique, duplicates = unique_episodes(episodes)

    episode_path = out_dir / "episodes.jsonl"
    write_jsonl(episode_path, (episode.to_dict() for episode in unique))

    export_episodes = weighted_export_episodes(unique, weight)
    lf = export_llamafactory(export_episodes, [], out_dir / "llamafactory", "traceotter_mixed_sft")
    _annotate_llamafactory_dataset(Path(lf["dataset"]), export_episodes)

    report = {
        "ok": True,
        "episodes": len(unique),
        "episodePath": str(episode_path),
        "reportPath": str(out_dir / "mix_report.json"),
        "llamafactory": lf,
        "localWeight": weight,
        "rawSourceCounts": source_counts(unique),
        "weightedSourceCounts": weighted_source_counts(unique, weight),
        "exportSourceCounts": source_counts([episode for episode in export_episodes if _should_export_for_sft(episode)]),
        "duplicatesSkipped": duplicates,
        "recordsSkipped": skipped,
    }
    report_path = out_dir / "mix_report.json"
    write_json(report_path, report)
    return report


def validate_local_weight(value: float) -> float:
    weight = float(value)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("--local-weight must be a positive numeric value")
    return weight


def collect_episodes(local: Path, adp: list[Path], open_swe: list[Path]) -> tuple[list[Episode], list[dict[str, object]]]:
    episodes = load_local_episodes(local)
    skipped: list[dict[str, object]] = []
    for path in discover_public_files(adp):
        loaded, failed = load_public_episodes(path, "adp")
        episodes.extend(loaded)
        skipped.extend(failed)
    for path in discover_public_files(open_swe):
        loaded, failed = load_public_episodes(path, "open_swe")
        episodes.extend(loaded)
        skipped.extend(failed)
    return episodes, skipped


def load_local_episodes(path: Path) -> list[Episode]:
    if not path.exists():
        raise FileNotFoundError(f"Local episode file does not exist: {path}")
    rows = read_jsonl(path)
    return [_episode_from_traceotter_row(row, path) for row in rows]


def discover_public_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Public dataset path does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() in PUBLIC_SUFFIXES:
                files.append(path)
            continue
        files.extend(sorted(child for child in path.rglob("*") if child.is_file() and child.suffix.lower() in PUBLIC_SUFFIXES))
    return sorted(files)


def load_public_episodes(path: Path, source: str) -> tuple[list[Episode], list[dict[str, object]]]:
    try:
        rows = _read_public_rows(path)
    except (json.JSONDecodeError, ValueError, TypeError, OSError) as exc:
        # A single corrupt public file should be recorded, not abort the whole mix.
        return [], [{"source": source, "path": str(path), "index": -1, "reason": f"file parse error: {exc}"}]
    episodes: list[Episode] = []
    skipped: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        try:
            episodes.append(normalize_public_record(row, source, path, index))
        except (KeyError, TypeError, ValueError) as exc:
            skipped.append({"source": source, "path": str(path), "index": index, "reason": str(exc)})
    return episodes, skipped


def normalize_public_record(row: dict[str, Any], source: str, path: Path, index: int) -> Episode:
    if not isinstance(row, dict):
        raise TypeError("record must be a JSON object")
    episode_id = _text(row, "episodeId", "episode_id", "id", "trajectory_id", "instance_id")
    user_goal = _text(row, "userGoal", "user_goal", "goal", "problem_statement", "instruction", "prompt")
    steps_data = row.get("steps") or row.get("trajectory") or row.get("messages") or row.get("events")
    steps = _normalize_steps(steps_data, user_goal)
    if not user_goal and steps:
        user_goal = steps[0].summary
    if not user_goal:
        raise ValueError("missing user goal")
    normalized_id = _episode_id(source, path, index, episode_id or user_goal)
    outcome_data = row.get("outcome") if isinstance(row.get("outcome"), dict) else {}
    labels_data = row.get("labels") if isinstance(row.get("labels"), dict) else {}
    return Episode(
        episode_id=normalized_id,
        source=source,
        source_path=str(path),
        cwd=_text(row, "cwd", "workspace", "repo_path"),
        repo=_text(row, "repo", "repository", "repo_name") or "unknown",
        started_at=_optional_text(row, "startedAt", "started_at", "created_at"),
        ended_at=_optional_text(row, "endedAt", "ended_at"),
        user_goal=user_goal,
        task_type=_text(row, "taskType", "task_type", "type") or "bug_fix",
        scope=_text(row, "scope") or "public_dataset",
        risk_class=_text(row, "riskClass", "risk_class") or "medium",
        steps=steps,
        artifacts=_list_of_dicts(row.get("artifacts")),
        outcome=Outcome(
            status=_text(outcome_data, "status") or _text(row, "status") or "completed",
            tests_run=_string_list(outcome_data.get("testsRun") or outcome_data.get("tests_run") or row.get("tests")),
            tests_passed=_first_optional_bool(outcome_data, "testsPassed", "tests_passed"),
            committed=_optional_bool(outcome_data.get("committed")),
            residual_risk=_string_list(outcome_data.get("residualRisk") or outcome_data.get("residual_risk")),
        ),
        labels=Labels(
            # default=True is INTENTIONAL here: this loader normalizes PUBLIC
            # CURATED datasets (ADP / Open-SWE, scope="public_dataset") which are
            # vetted training data by construction — imitation-worthy unless a
            # record explicitly says otherwise. (Reviewed under proof-integrity
            # P1.6 and confirmed NOT the constant/circular bug class — the raw-
            # trace adapter grounds should_imitate in real signals instead.)
            should_imitate=_first_optional_bool(labels_data, "shouldImitate", "should_imitate", default=True),
            useful_skill_candidates=_string_list(labels_data.get("usefulSkillCandidates") or labels_data.get("useful_skill_candidates")),
            failure_modes=_string_list(labels_data.get("failureModes") or labels_data.get("failure_modes")),
            user_preference_signals=_string_list(labels_data.get("userPreferenceSignals") or labels_data.get("user_preference_signals")),
            process_score=float(labels_data.get("processScore") or labels_data.get("process_score") or 0.5),
            cost_efficiency_score=float(labels_data.get("costEfficiencyScore") or labels_data.get("cost_efficiency_score") or 0.0),
        ),
    )


def unique_episodes(episodes: list[Episode]) -> tuple[list[Episode], int]:
    seen: set[str] = set()
    unique: list[Episode] = []
    duplicates = 0
    for episode in episodes:
        if episode.episode_id in seen:
            duplicates += 1
            continue
        seen.add(episode.episode_id)
        unique.append(episode)
    return unique, duplicates


def source_counts(episodes: list[Episode]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for episode in episodes:
        counts[episode.source] = counts.get(episode.source, 0) + 1
    return dict(sorted(counts.items()))


def weighted_source_counts(episodes: list[Episode], local_weight: float) -> dict[str, int]:
    # Report the integer replication actually used by weighted_export_episodes so
    # the report and the generated dataset agree.
    local_copies = max(1, math.ceil(local_weight))
    counts: dict[str, int] = {}
    for episode in episodes:
        weight = local_copies if episode.source == "local" else 1
        counts[episode.source] = counts.get(episode.source, 0) + weight
    return dict(sorted(counts.items()))


def weighted_export_episodes(episodes: list[Episode], local_weight: float) -> list[Episode]:
    local_copies = max(1, math.ceil(local_weight))
    weighted: list[Episode] = []
    for episode in episodes:
        copies = local_copies if episode.source == "local" else 1
        weighted.extend([episode] * copies)
    return weighted


def _annotate_llamafactory_dataset(path: Path, export_episodes: list[Episode]) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    exported = [episode for episode in export_episodes if _should_export_for_sft(episode)]
    if len(rows) != len(exported):
        raise ValueError("LLaMA-Factory export row count did not match weighted episode count")
    for row, episode in zip(rows, exported):
        row["provenance"] = {"source": episode.source, "sourcePath": episode.source_path, "episodeId": episode.episode_id}
    write_json(path, rows)


def _read_public_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("episodes", "trajectories", "records", "data"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return [payload]
    raise TypeError(f"Unsupported JSON payload in {path}")


def _episode_from_traceotter_row(item: dict[str, Any], path: Path) -> Episode:
    steps = [
        Step(
            index=step["index"],
            actor=step["actor"],
            action_kind=step["action_kind"] if "action_kind" in step else step.get("actionKind", "other"),
            summary=step["summary"],
            command=step.get("command"),
            files=step.get("files", []),
            output_digest=step.get("outputDigest"),
            grounded_in_evidence=bool(step.get("groundedInEvidence", False)),
            reversible=bool(step.get("reversible", True)),
            noisy=bool(step.get("noisy", False)),
        )
        for step in item.get("steps", [])
    ]
    outcome_data = item.get("outcome", {})
    label_data = item.get("labels", {})
    return Episode(
        episode_id=item["episodeId"],
        source="local",
        source_path=item.get("sourcePath", str(path)),
        cwd=item.get("cwd", ""),
        repo=item.get("repo", "unknown"),
        started_at=item.get("startedAt"),
        ended_at=item.get("endedAt"),
        user_goal=item.get("userGoal", ""),
        task_type=item.get("taskType", "unknown"),
        scope=item.get("scope", "unknown"),
        risk_class=item.get("riskClass", "medium"),
        steps=steps,
        artifacts=item.get("artifacts", []),
        outcome=Outcome(
            status=outcome_data.get("status", "unknown"),
            tests_run=outcome_data.get("testsRun", []),
            tests_passed=outcome_data.get("testsPassed"),
            committed=outcome_data.get("committed"),
            residual_risk=outcome_data.get("residualRisk", []),
        ),
        labels=Labels(
            should_imitate=bool(label_data.get("shouldImitate", False)),
            useful_skill_candidates=label_data.get("usefulSkillCandidates", []),
            failure_modes=label_data.get("failureModes", []),
            user_preference_signals=label_data.get("userPreferenceSignals", []),
            process_score=float(label_data.get("processScore", 0.0)),
            cost_efficiency_score=float(label_data.get("costEfficiencyScore", 0.0)),
        ),
    )


def _normalize_steps(value: Any, user_goal: str) -> list[Step]:
    if value is None:
        return [Step(index=0, actor="user", action_kind="other", summary=user_goal)] if user_goal else []
    if not isinstance(value, list):
        raise TypeError("steps must be a list")
    steps: list[Step] = []
    for index, item in enumerate(value):
        if isinstance(item, str):
            summary = item
            actor = "assistant"
            action_kind = "other"
            command = None
            files: list[str] = []
        elif isinstance(item, dict):
            summary = _step_summary(item)
            actor = _text(item, "actor", "role") or "assistant"
            action_kind = _text(item, "action_kind", "actionKind", "type", "kind") or _infer_action(summary)
            command = _optional_text(item, "command", "cmd")
            files = _string_list(item.get("files") or item.get("file_paths"))
        else:
            raise TypeError(f"step {index} must be an object or string")
        if not summary:
            raise ValueError(f"step {index} missing summary")
        steps.append(Step(index=index, actor=actor, action_kind=action_kind, summary=summary, command=command, files=files, grounded_in_evidence=bool(command or files)))
    return steps


def _step_summary(item: dict[str, Any]) -> str:
    for key in ("summary", "content", "text", "message", "observation"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    action = item.get("action")
    if isinstance(action, dict):
        return _step_summary(action)
    if isinstance(action, str) and action.strip():
        return action.strip()
    return ""


def _infer_action(summary: str) -> str:
    lowered = summary.lower()
    if "pytest" in lowered or "test" in lowered:
        return "test"
    if "edit" in lowered or "patch" in lowered or "write" in lowered:
        return "edit"
    if "read" in lowered or "inspect" in lowered:
        return "read"
    if "plan" in lowered:
        return "plan"
    return "other"


def _episode_id(source: str, path: Path, index: int, seed: str) -> str:
    digest = hashlib.sha1(f"{path}:{index}:{seed}".encode("utf-8")).hexdigest()[:12]
    return f"{source}_{digest}"


def _text(data: dict[str, Any], *keys: str) -> str:
    value = _optional_text(data, *keys)
    return value or ""


def _optional_text(data: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _first_optional_bool(data: dict[str, Any], *keys: str, default: bool | None = None) -> bool | None:
    for key in keys:
        value = _optional_bool(data.get(key))
        if value is not None:
            return value
    return default
