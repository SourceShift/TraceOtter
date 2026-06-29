"""Dataset quality gates for normalized TraceOtter episodes."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io import read_jsonl, write_json, write_jsonl


SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?i:(api[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[^'\"\s]{12,}))"
)
PRIVATE_PATH_RE = re.compile(r"(/Users/[^/\s]+|/home/[^/\s]+|/Volumes/[^/\s]+|[A-Za-z]:\\Users\\[^\\\s]+)")
IMPLEMENTATION_TASKS = {"bug_fix", "code_fix", "implementation", "training", "feature", "refactor"}
EXCLUDED_TYPES = {
    "secret",
    "duplicate",
    "empty_goal",
    "noisy_only",
    "failed_trace",
    "overlong",
    "adp_schema",
}
# private_path is NOT excluding: every local episode has an absolute cwd/source
# path, so excluding on it empties the dataset. We redact instead (see below).
OVERLONG_CHARS = 32_000


def run_quality(episodes_path: Path, out_dir: Path, fail_on: str = "", adp_validate: bool = False) -> dict[str, Any]:
    rows = read_jsonl(episodes_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    warning_records: list[dict[str, Any]] = []
    warning_types_by_episode: dict[str, set[str]] = defaultdict(set)
    seen_signatures: dict[str, str] = {}
    source_counts: Counter[str] = Counter()
    task_type_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()

    for index, episode in enumerate(rows):
        episode_id = str(episode.get("episodeId") or f"row-{index}")
        source_counts[str(episode.get("source", "unknown"))] += 1
        task_type_counts[str(episode.get("taskType", "unknown"))] += 1
        status_counts[_outcome_status(episode)] += 1
        for warning_type, message, exclude in _episode_warnings(episode, adp_validate):
            _add_warning(warning_records, warning_types_by_episode, episode_id, warning_type, message, exclude)

        signature = _episode_signature(episode)
        duplicate_of = seen_signatures.get(signature)
        if duplicate_of:
            _add_warning(
                warning_records,
                warning_types_by_episode,
                episode_id,
                "duplicate",
                f"Episode duplicates or nearly duplicates {duplicate_of}.",
                True,
            )
        else:
            seen_signatures[signature] = episode_id

    for warning_type, message in _dataset_warnings(source_counts):
        _add_warning(warning_records, warning_types_by_episode, "dataset", warning_type, message, False)

    warning_counts = Counter(record["type"] for record in warning_records)
    filtered_rows = [
        _redact_private_paths(episode)
        for index, episode in enumerate(rows)
        if not (warning_types_by_episode.get(str(episode.get("episodeId") or f"row-{index}"), set()) & EXCLUDED_TYPES)
    ]

    report_path = out_dir / "report.json"
    markdown_path = out_dir / "report.md"
    warnings_path = out_dir / "warnings.jsonl"
    filtered_path = out_dir / "filtered_episodes.jsonl"
    write_jsonl(warnings_path, warning_records)
    write_jsonl(filtered_path, filtered_rows)

    fail_types = {item.strip() for item in fail_on.split(",") if item.strip()}
    failing_warning_types = sorted(fail_types & set(warning_counts))
    report = {
        "ok": not failing_warning_types,
        "episodes": len(rows),
        "filteredEpisodes": len(filtered_rows),
        "warnings": len(warning_records),
        "warningCounts": dict(sorted(warning_counts.items())),
        "sourceCounts": dict(sorted(source_counts.items())),
        "taskTypeCounts": dict(sorted(task_type_counts.items())),
        "statusCounts": dict(sorted(status_counts.items())),
        "failingWarningTypes": failing_warning_types,
        "artifacts": {
            "report": str(report_path),
            "markdown": str(markdown_path),
            "warnings": str(warnings_path),
            "filteredEpisodes": str(filtered_path),
        },
    }
    write_json(report_path, report)
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _episode_warnings(episode: dict[str, Any], adp_validate: bool) -> list[tuple[str, str, bool]]:
    warnings: list[tuple[str, str, bool]] = []
    if not str(episode.get("userGoal", "")).strip():
        warnings.append(("empty_goal", "Episode has no user goal.", True))
    if _has_secret(episode):
        warnings.append(("secret", "Episode contains a secret-like string.", True))
    if _noisy_only(episode):
        warnings.append(("noisy_only", "Episode has no useful non-noisy trajectory steps.", True))
    if _outcome_status(episode) in {"failed", "crash"} and bool(episode.get("labels", {}).get("shouldImitate", False)):
        warnings.append(("failed_trace", "Failed trace is marked as imitable.", True))
    if _is_implementation_like(episode) and not _has_verification(episode):
        warnings.append(("missing_verification", "Implementation-like task has no recorded verification.", False))
    if _episode_size(episode) > OVERLONG_CHARS:
        warnings.append(("overlong", "Episode exceeds the training cutoff budget.", True))
    if _has_private_path(episode):
        warnings.append(("private_path", "Episode contains private absolute paths (redacted in filtered output).", False))
    if adp_validate:
        for message in _adp_schema_violations(episode):
            warnings.append(("adp_schema", message, True))
    return warnings


def _add_warning(
    records: list[dict[str, Any]],
    by_episode: dict[str, set[str]],
    episode_id: str,
    warning_type: str,
    message: str,
    exclude: bool,
) -> None:
    records.append(
        {
            "episodeId": episode_id,
            "type": warning_type,
            "message": message,
            "severity": "error" if exclude else "warning",
            "exclude": exclude,
        }
    )
    by_episode[episode_id].add(warning_type)


def _dataset_warnings(source_counts: Counter[str]) -> list[tuple[str, str]]:
    total = sum(source_counts.values())
    if total < 4 or not source_counts:
        return []
    source, count = source_counts.most_common(1)[0]
    if count / total > 0.8:
        return [("source_imbalance", f"Source {source} accounts for {count} of {total} episodes.")]
    return []


def _episode_signature(episode: dict[str, Any]) -> str:
    parts = [str(episode.get("userGoal", "")).strip().lower()]
    parts.extend(str(step.get("summary", "")).strip().lower() for step in episode.get("steps", [])[:10])
    normalized = " ".join(" ".join(parts).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _has_secret(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_secret(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_secret(item) for item in value)
    if isinstance(value, str):
        return bool(SECRET_RE.search(value))
    return False


def _has_private_path(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_private_path(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_private_path(item) for item in value)
    if isinstance(value, str):
        return bool(PRIVATE_PATH_RE.search(value))
    return False


def _noisy_only(episode: dict[str, Any]) -> bool:
    steps = episode.get("steps", [])
    if not steps:
        return True
    return all(bool(step.get("noisy", False)) for step in steps)


def _outcome_status(episode: dict[str, Any]) -> str:
    outcome = episode.get("outcome", {})
    if isinstance(outcome, dict):
        return str(outcome.get("status", "unknown"))
    return "unknown"


def _is_implementation_like(episode: dict[str, Any]) -> bool:
    task_type = str(episode.get("taskType", "unknown"))
    if task_type in IMPLEMENTATION_TASKS:
        return True
    return any(step.get("action_kind") in {"edit", "test"} or step.get("actionKind") in {"edit", "test"} for step in episode.get("steps", []))


def _has_verification(episode: dict[str, Any]) -> bool:
    outcome = episode.get("outcome", {})
    if isinstance(outcome, dict) and outcome.get("testsRun"):
        return True
    return any((step.get("action_kind") or step.get("actionKind")) == "test" for step in episode.get("steps", []))


def _episode_size(episode: dict[str, Any]) -> int:
    # Measure the rendered SFT example the exporter actually emits (goal +
    # truncated step summaries for the first 20 steps + recorded tests), not the
    # full raw episode JSON, which the exporter never sends to training.
    size = len(str(episode.get("userGoal", "")))
    for step in episode.get("steps", [])[:20]:
        size += len(str(step.get("summary", ""))[:240])
    outcome = episode.get("outcome", {})
    if isinstance(outcome, dict):
        size += sum(len(str(cmd)) for cmd in outcome.get("testsRun", []))
    return size


def _redact_private_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _redact_private_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_private_paths(item) for item in value]
    if isinstance(value, str):
        return PRIVATE_PATH_RE.sub("<path>", value)
    return value


def _adp_schema_violations(episode: dict[str, Any]) -> list[str]:
    violations: list[str] = []
    for key in ("episodeId", "source", "sourcePath", "userGoal", "steps", "outcome", "labels"):
        if key not in episode:
            violations.append(f"ADP conformance violation: missing {key}.")
    if not isinstance(episode.get("steps"), list):
        violations.append("ADP conformance violation: steps must be a list.")
        return violations
    for index, step in enumerate(episode.get("steps", [])):
        if not isinstance(step, dict):
            violations.append(f"ADP conformance violation: step {index} must be an object.")
            continue
        for key in ("index", "actor", "summary"):
            if key not in step:
                violations.append(f"ADP conformance violation: step {index} missing {key}.")
        if "action_kind" not in step and "actionKind" not in step:
            violations.append(f"ADP conformance violation: step {index} missing action kind.")
    return violations


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# TraceOtter Quality Report",
        "",
        f"- ok: {report['ok']}",
        f"- episodes: {report['episodes']}",
        f"- filtered episodes: {report['filteredEpisodes']}",
        f"- warnings: {report['warnings']}",
        "",
        "## Warning Counts",
        "",
    ]
    warning_counts = report["warningCounts"]
    if warning_counts:
        lines.extend(f"- {key}: {value}" for key, value in warning_counts.items())
    else:
        lines.append("- none: 0")
    lines.extend(["", "## Artifacts", ""])
    lines.extend(f"- {key}: {value}" for key, value in report["artifacts"].items())
    return "\n".join(lines) + "\n"
