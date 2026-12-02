"""TraceOtter pipeline orchestration."""

from __future__ import annotations

from pathlib import Path

from .adapters import _redact_episode, discover_files, parse_file
from .exporters import export_llamafactory
from .io import read_jsonl, write_json, write_jsonl
from .mini_ork_export import covered_session_ids, export_producer, is_mini_ork_export, parse_mini_ork_export
from .models import Episode
from .quality import run_quality
from .skills import consolidate_skills


def ingest(roots: list[Path], out_dir: Path, limit_files: int | None = None, max_events_per_file: int | None = None) -> dict[str, object]:
    missing_roots = [str(root) for root in roots if not root.exists()]
    # A mistyped path should be a clear error, not a silent empty success.
    if roots and len(missing_roots) == len(roots):
        raise FileNotFoundError(
            "None of the supplied input roots exist: " + ", ".join(missing_roots)
        )
    # The limit applies per root, so a large first source (thousands of Claude
    # sessions) cannot starve the Codex or mini-ork roots after it.
    files: list[Path] = []
    for root in roots:
        found = discover_files([root])
        files.extend(found[:limit_files] if limit_files else found)
    files = sorted(set(files))
    exports = [path for path in files if is_mini_ork_export(path)]
    covered = covered_session_ids(exports)
    episodes: list[Episode] = []
    skipped = 0
    legacy_artifacts = 0
    duplicate_sessions = 0
    labelled_by: list[dict[str, object]] = []
    for path in files:
        if path in exports:
            # One mini-ork export file holds one record per run.
            runs = [_redact_episode(e) for e in parse_mini_ork_export(path)]
            episodes.extend(runs)
            labelled_by.append({**export_producer(path), "runs": len(runs),
                                "verifiedRuns": sum(e.labels.should_imitate for e in runs)})
            continue
        if covered and _is_covered_session(path, covered):
            # The same node's session, already in the export with its verifier label.
            duplicate_sessions += 1
            continue
        episode = parse_file(path, max_events=max_events_per_file)
        if episode is None:
            skipped += 1
            continue
        if path.suffix != ".jsonl":
            legacy_artifacts += 1
        episodes.append(episode)
    warnings: list[str] = []
    if legacy_artifacts:
        warnings.append(
            f"{legacy_artifacts} mini-ork run file(s) were scraped by the deprecated --mini-ork path. "
            "Their labels are keywords, not verifier evidence, so they are never imitated. "
            "Export runs with `mini-ork traceotter export` and pass the file to --mini-ork-export."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    episode_path = out_dir / "episodes.jsonl"
    write_jsonl(episode_path, (episode.to_dict() for episode in episodes))
    write_json(
        out_dir / "manifest.json",
        {
            "roots": [str(root) for root in roots],
            "missingRoots": missing_roots,
            "filesDiscovered": len(files),
            "episodesWritten": len(episodes),
            "skipped": skipped,
            "legacyMiniOrkArtifacts": legacy_artifacts,
            "duplicateMiniOrkSessions": duplicate_sessions,
            "labelledBy": labelled_by,
            "warnings": warnings,
            "episodePath": str(episode_path),
        },
    )
    return {"episodes": episodes, "episode_path": episode_path, "files": len(files), "skipped": skipped,
            "missing_roots": missing_roots, "warnings": warnings, "duplicate_sessions": duplicate_sessions,
            "labelled_by": labelled_by}


def _is_covered_session(path: Path, covered: set[str]) -> bool:
    """A Claude file is ``<session>.jsonl`` (its subagents live under ``<session>/``);
    a Codex rollout ends in its session id."""
    return (path.stem in covered or path.stem[-36:] in covered
            or any(part in covered for part in path.parent.parts))


def run_pipeline(roots: list[Path], out_dir: Path, limit_files: int | None = None, max_events_per_file: int | None = None) -> dict[str, object]:
    result = ingest(roots, out_dir, limit_files=limit_files, max_events_per_file=max_events_per_file)
    episodes = result["episodes"]
    assert isinstance(episodes, list)
    skills = consolidate_skills(episodes)
    skill_path = out_dir / "skills.json"
    write_json(skill_path, [skill.to_dict() for skill in skills])
    quality = run_quality(result["episode_path"], out_dir / "quality")
    filtered_path = Path(quality["artifacts"]["filteredEpisodes"])
    filtered_ids = {str(row.get("episodeId")) for row in read_jsonl(filtered_path)}
    export_episodes = [episode for episode in episodes if episode.episode_id in filtered_ids]
    lf = export_llamafactory(export_episodes, skills, out_dir / "llamafactory")
    report = {
        "episodes": len(episodes),
        "ingestWarnings": result["warnings"],
        "sources": _source_counts(episodes),
        # Whose verifiers labelled the runs, so the credit travels with the data.
        "labelledBy": result["labelled_by"],
        "skills": len(skills),
        "episodePath": str(result["episode_path"]),
        "skillPath": str(skill_path),
        "quality": {
            "warnings": quality["warnings"],
            "warningCounts": quality["warningCounts"],
            "filteredEpisodes": quality["filteredEpisodes"],
            "artifacts": quality["artifacts"],
        },
        "llamafactory": lf,
    }
    write_json(out_dir / "report.json", report)
    return report


def _source_counts(episodes: list[Episode]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for episode in episodes:
        row = counts.setdefault(episode.source, {"episodes": 0, "shouldImitate": 0})
        row["episodes"] += 1
        row["shouldImitate"] += int(episode.labels.should_imitate)
    return counts
