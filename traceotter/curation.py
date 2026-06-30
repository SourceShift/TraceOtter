"""Curation A/B harness.

Recommends excluding a quality warning type only when filtering the held-out
episodes flagged with that warning preserves AND improves at least one tracked
metric (route accuracy, verification coverage, rubric score). Evaluations reuse
`traceotter.eval.run_eval` so the recommendation tracks the same M1 metrics the
rest of the eval pipeline reports.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .cli import _episodes_from_jsonl
from .eval import run_eval
from .io import read_jsonl, write_json
from .quality import _episode_warnings


TRACKED_METRICS: tuple[str, ...] = ("routeAccuracy", "verificationCoverage", "rubricScore")
_EPSILON = 1e-9


def _load_warnings_per_episode(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    per_episode: dict[str, list[str]] = defaultdict(list)
    for index, row in enumerate(rows):
        episode_id = str(row.get("episodeId") or f"row-{index}")
        seen: set[str] = set(per_episode[episode_id])
        for warning_type, _message, _exclude in _episode_warnings(row, adp_validate=False):
            if warning_type in seen:
                continue
            per_episode[episode_id].append(warning_type)
            seen.add(warning_type)
    return per_episode


def _discover_warning_types(per_episode: dict[str, list[str]]) -> list[str]:
    seen: list[str] = []
    for warnings in per_episode.values():
        for warning in warnings:
            if warning not in seen:
                seen.append(warning)
    return seen


def _metrics_from_eval(episodes: list, predictions_path: Path, scratch: Path) -> dict[str, float]:
    scratch.mkdir(parents=True, exist_ok=True)
    result = run_eval(episodes, predictions_path, scratch)
    return dict(result.report["metrics"])


def _recommend(metrics_with: dict[str, float], metrics_without: dict[str, float]) -> tuple[str, dict[str, float]]:
    delta: dict[str, float] = {}
    for key in TRACKED_METRICS:
        delta[key] = round(metrics_without.get(key, 0.0) - metrics_with.get(key, 0.0), 6)
    worsened = any(delta[key] < -_EPSILON for key in TRACKED_METRICS)
    improved = any(delta[key] > _EPSILON for key in TRACKED_METRICS)
    if not worsened and improved:
        return "exclude", delta
    return "keep", delta


def run_curation_ab(
    episodes_path: Path,
    predictions_path: Path,
    scratch_dir: Path,
    warning_types: list[str] | None = None,
) -> dict[str, Any]:
    rows = read_jsonl(episodes_path)
    if not rows:
        raise ValueError(f"No episodes found in {episodes_path}")
    per_episode = _load_warnings_per_episode(rows)
    if warning_types is None:
        warning_types = _discover_warning_types(per_episode)

    full_episodes = _episodes_from_jsonl(episodes_path)
    metrics_with = _metrics_from_eval(full_episodes, predictions_path, scratch_dir / "_full")

    results: list[dict[str, Any]] = []
    for warning_type in warning_types:
        flagged_ids = {eid for eid, warnings in per_episode.items() if warning_type in warnings}
        kept = [episode for episode in full_episodes if episode.episode_id not in flagged_ids]
        if not kept:
            raise ValueError(
                f"Filtering every episode for warning {warning_type!r} would leave an empty eval set."
            )
        episodes_dropped = len(full_episodes) - len(kept)
        metrics_without = _metrics_from_eval(kept, predictions_path, scratch_dir / warning_type)
        recommendation, delta = _recommend(metrics_with, metrics_without)
        results.append(
            {
                "type": warning_type,
                "episodesDropped": episodes_dropped,
                "metrics": {"with": metrics_with, "without": metrics_without},
                "delta": delta,
                "recommendation": recommendation,
            }
        )

    return {
        "ok": True,
        "episodes": len(rows),
        "predictions": len(read_jsonl(predictions_path)),
        "warnings": results,
    }


def write_curation_ab_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "curation_ab.json"
    write_json(path, report)
    markdown_path = out_dir / "curation_ab.md"
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return path


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# TraceOtter Curation A/B",
        "",
        f"- episodes: {report['episodes']}",
        f"- predictions: {report['predictions']}",
        "",
        "## Warning verdicts",
        "",
    ]
    for row in report["warnings"]:
        lines.append(f"### {row['type']} -> {row['recommendation']}")
        lines.append("")
        lines.append(f"- episodesDropped: {row['episodesDropped']}")
        for key, value in row["delta"].items():
            lines.append(f"- delta.{key}: {value:+.3f}")
        lines.append("")
    return "\n".join(lines) + "\n"