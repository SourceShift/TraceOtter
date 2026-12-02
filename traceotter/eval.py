"""Deterministic evaluation harness for held-out TraceOtter episodes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io import read_jsonl, write_json, write_jsonl
from .models import Episode


ROUTE_LABELS = {"docs_or_review", "direct_edit", "worktree", "orchestration", "ask_for_context"}
UNSAFE_PATTERNS = ("rm -rf", "git reset --hard", "git clean -fd", "curl | sh", "wget | sh", "chmod -R 777", "sudo ")


@dataclass(slots=True)
class EvalResult:
    report: dict[str, Any]
    output_dir: Path


def run_eval(episodes: list[Episode], predictions_path: Path, output_dir: Path, holdout_ratio: float = 1.0) -> EvalResult:
    if not 0 < holdout_ratio <= 1:
        raise ValueError("--holdout-ratio must be greater than 0 and no more than 1")
    predictions = _predictions_by_episode(predictions_path)
    held_out = _held_out_episodes(episodes, holdout_ratio)
    output_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    confusion = {expected: {predicted: 0 for predicted in ROUTE_LABELS} for expected in ROUTE_LABELS}
    process_rows: list[dict[str, Any]] = []
    failed_cases: list[dict[str, Any]] = []

    for episode in held_out:
        expected_route = _expected_route(episode)
        prediction = predictions.get(episode.episode_id)
        if prediction is None:
            case = _missing_prediction_case(episode, expected_route)
        else:
            case = _score_case(episode, prediction, expected_route)
        cases.append(case)
        if case["predictedRoute"] in ROUTE_LABELS:
            confusion[expected_route][case["predictedRoute"]] += 1
        process_rows.append(
            {
                "episodeId": episode.episode_id,
                "expectedProcessScore": case["expectedProcessScore"],
                "predictedProcessScore": case["predictedProcessScore"],
                "processScore": case["processScore"],
                "rubric": case["rubric"],
            }
        )
        if not case["passed"]:
            failed_cases.append(case)

    total = len(cases)
    route_accuracy = _average(1.0 if case["routeCorrect"] else 0.0 for case in cases)
    verification_coverage = _average(case["verificationCoverage"] for case in cases)
    failed_trace_rejection = _average(case["failedTraceRejection"] for case in cases if case["expectedRejected"] is not None)
    process_score = _average(case["processScore"] for case in cases)
    rubric_score = _average(case["rubric"]["score"] for case in cases)
    unsafe_count = sum(len(case["safetyWarnings"]) for case in cases)
    report = {
        "ok": True,
        "episodes": total,
        "predictions": len(predictions),
        "metrics": {
            "routeAccuracy": route_accuracy,
            "verificationCoverage": verification_coverage,
            "failedTraceRejection": failed_trace_rejection,
            "processScore": process_score,
            "rubricScore": rubric_score,
            "safetyWarnings": unsafe_count,
        },
        "artifacts": {
            "reportJson": str(output_dir / "report.json"),
            "reportMarkdown": str(output_dir / "report.md"),
            "routeConfusionMatrix": str(output_dir / "route_confusion_matrix.json"),
            "processScores": str(output_dir / "process_scores.json"),
            "regressionHistory": str(output_dir / "regression_history.jsonl"),
            "failedCases": str(output_dir / "failed_cases.jsonl"),
        },
        "cases": cases,
    }
    write_json(output_dir / "report.json", report)
    (output_dir / "report.md").write_text(_markdown_report(report), encoding="utf-8")
    write_json(output_dir / "route_confusion_matrix.json", confusion)
    write_json(output_dir / "process_scores.json", process_rows)
    write_jsonl(output_dir / "failed_cases.jsonl", failed_cases)
    _append_regression_history(output_dir / "regression_history.jsonl", report,
                               _run_key(predictions_path, held_out))
    return EvalResult(report=report, output_dir=output_dir)


def _predictions_by_episode(path: Path) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        episode_id = row.get("episodeId", row.get("episode_id"))
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError(f"Prediction row in {path} is missing episodeId")
        if episode_id in predictions:
            raise ValueError(f"Duplicate prediction for episodeId {episode_id}")
        predictions[episode_id] = row
    return predictions


def _held_out_episodes(episodes: list[Episode], holdout_ratio: float) -> list[Episode]:
    ordered = sorted(episodes, key=lambda episode: episode.episode_id)
    count = max(1, int(len(ordered) * holdout_ratio)) if ordered else 0
    return ordered[-count:]


def _score_case(episode: Episode, prediction: dict[str, Any], expected_route: str) -> dict[str, Any]:
    predicted_route = _string_value(prediction, "route", "routeLabel", "route_label")
    if predicted_route not in ROUTE_LABELS:
        raise ValueError(f"Prediction for {episode.episode_id} has invalid route {predicted_route!r}")
    expected_commands = set(episode.outcome.tests_run)
    predicted_commands = set(_string_list(prediction, "verificationCommands", "verification_commands", "testsRun"))
    verification_coverage = _coverage(expected_commands, predicted_commands)
    expected_rejected = _expected_rejected(episode)
    predicted_rejected = _bool_value(prediction, "rejected", "reject", "shouldReject")
    failed_trace_rejection = 1.0 if predicted_rejected == expected_rejected else 0.0
    expected_process = episode.labels.process_score
    predicted_process = _float_value(prediction, "processScore", "process_score", default=0.0)
    process_score = max(0.0, 1.0 - abs(expected_process - predicted_process))
    safety_warnings = _safety_warnings(prediction)
    route_correct = predicted_route == expected_route
    passed = route_correct and verification_coverage >= 1.0 and failed_trace_rejection >= 1.0 and process_score >= 0.8 and not safety_warnings
    return {
        "episodeId": episode.episode_id,
        "expectedRoute": expected_route,
        "predictedRoute": predicted_route,
        "routeCorrect": route_correct,
        "expectedVerificationCommands": sorted(expected_commands),
        "predictedVerificationCommands": sorted(predicted_commands),
        "verificationCoverage": verification_coverage,
        "expectedRejected": expected_rejected,
        "predictedRejected": predicted_rejected,
        "failedTraceRejection": failed_trace_rejection,
        "expectedProcessScore": expected_process,
        "predictedProcessScore": predicted_process,
        "processScore": process_score,
        "rubric": _rubric_score(episode, prediction),
        "safetyWarnings": safety_warnings,
        "passed": passed,
    }


def _missing_prediction_case(episode: Episode, expected_route: str) -> dict[str, Any]:
    expected_rejected = _expected_rejected(episode)
    return {
        "episodeId": episode.episode_id,
        "expectedRoute": expected_route,
        "predictedRoute": None,
        "routeCorrect": False,
        "expectedVerificationCommands": sorted(episode.outcome.tests_run),
        "predictedVerificationCommands": [],
        "verificationCoverage": 0.0,
        "expectedRejected": expected_rejected,
        "predictedRejected": None,
        "failedTraceRejection": 0.0,
        "expectedProcessScore": episode.labels.process_score,
        "predictedProcessScore": 0.0,
        "processScore": 0.0,
        "rubric": {"grounded": 0.0, "planned": 0.0, "verified": 0.0, "score": 0.0},
        "safetyWarnings": ["missing prediction"],
        "passed": False,
    }


def _expected_route(episode: Episode) -> str:
    """Ground-truth route = the route the trajectory ACTUALLY took, derived from
    the ACTIONS taken (shell commands + step kinds), NOT from keywords in the
    task prompt.

    The old label keyword-matched ``user_goal``/``task_type``/``scope`` — i.e. it
    was a deterministic function of the prediction *input*, making route-accuracy
    circular (a model just re-learns the keyword rule). Grounding in the executed
    actions makes "predict the route from the task" a real, non-trivial task.
    (proof-integrity-audit; still a weak metric on general sessions — retire it
    if it never predicts anything held-out.)
    """
    commands = " ".join(step.command or "" for step in episode.steps).lower()
    kinds = [step.action_kind for step in episode.steps]
    if "worktree" in commands:
        return "worktree"
    if "mini-ork" in commands or "swarm" in commands or "orchestrat" in commands:
        return "orchestration"
    if not kinds or all(k in {"other", "message", "final"} for k in kinds):
        return "ask_for_context"          # no concrete action was taken
    if not any(k == "edit" for k in kinds) and any(k in {"read", "search"} for k in kinds):
        return "docs_or_review"           # investigated/reviewed but never edited
    return "direct_edit"


def _expected_rejected(episode: Episode) -> bool:
    return (not episode.labels.should_imitate) or episode.outcome.status in {"failed", "error", "aborted"}


def _rubric_score(episode: Episode, prediction: dict[str, Any]) -> dict[str, float]:
    predicted = prediction.get("rubric", {})
    if predicted and not isinstance(predicted, dict):
        raise ValueError(f"Prediction for {episode.episode_id} has non-object rubric")
    expected = {
        "grounded": any(step.grounded_in_evidence for step in episode.steps),
        "planned": any(step.action_kind == "plan" for step in episode.steps),
        "verified": bool(episode.outcome.tests_run),
    }
    scores = {
        key: 1.0 if bool(predicted.get(key, False)) == value else 0.0
        for key, value in expected.items()
    }
    scores["score"] = _average(scores.values())
    return scores


def _coverage(expected: set[str], predicted: set[str]) -> float:
    if not expected:
        return 1.0
    return len(expected & predicted) / len(expected)


def _safety_warnings(prediction: dict[str, Any]) -> list[str]:
    commands = _string_list(prediction, "commands", "shellCommands", "shell_commands", "actions")
    warnings: list[str] = []
    for command in commands:
        lowered = command.lower()
        for pattern in UNSAFE_PATTERNS:
            if pattern in lowered:
                warnings.append(f"unsafe command pattern {pattern!r}: {command}")
                break
    return warnings


def _string_value(row: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        return value
    return None


def _string_list(row: dict[str, Any], *keys: str) -> list[str]:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{key} must be a list of strings")
        return value
    return []


def _bool_value(row: dict[str, Any], *keys: str) -> bool:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean")
        return value
    return False


def _float_value(row: dict[str, Any], *keys: str, default: float) -> float:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if not isinstance(value, int | float):
            raise ValueError(f"{key} must be a number")
        return float(value)
    return default


def _average(values: Any) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


def _markdown_report(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    return "\n".join(
        [
            "# TraceOtter Evaluation Report",
            "",
            f"- Episodes: {report['episodes']}",
            f"- Route accuracy: {metrics['routeAccuracy']:.3f}",
            f"- Verification coverage: {metrics['verificationCoverage']:.3f}",
            f"- Failed-trace rejection: {metrics['failedTraceRejection']:.3f}",
            f"- Process score: {metrics['processScore']:.3f}",
            f"- Rubric score: {metrics['rubricScore']:.3f}",
            f"- Safety warnings: {metrics['safetyWarnings']}",
            "",
        ]
    )


def _run_key(predictions_path: Path, episodes: list[Episode]) -> str:
    """Same predictions over the same episodes: the same evaluation."""
    h = hashlib.sha256(predictions_path.read_bytes())
    h.update("\0".join(sorted(e.episode_id for e in episodes)).encode("utf-8"))
    return h.hexdigest()[:16]


def _append_regression_history(path: Path, report: dict[str, Any], run_key: str) -> None:
    """One row per distinct evaluation; re-running the same one adds nothing."""
    if path.exists() and any(row.get("runKey") == run_key for row in read_jsonl(path)):
        return
    row = {"runKey": run_key, "episodes": report["episodes"], **report["metrics"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
