"""MemP-inspired procedural memory consolidation."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from .models import Episode, Skill


def consolidate_skills(episodes: list[Episode], min_support: int = 1) -> list[Skill]:
    grouped: dict[str, list[Episode]] = defaultdict(list)
    for episode in episodes:
        for candidate in episode.labels.useful_skill_candidates:
            grouped[_normalize(candidate)].append(episode)

    skills: list[Skill] = []
    for title, source_episodes in sorted(grouped.items()):
        if len(source_episodes) < min_support:
            continue
        source_episodes = sorted(source_episodes, key=lambda ep: ep.episode_id)
        source_ids = [ep.episode_id for ep in source_episodes]
        skill_id = "skill_" + hashlib.sha256((title + ",".join(source_ids)).encode("utf-8")).hexdigest()[:12]
        confidence = _confidence(source_episodes)
        skills.append(
            Skill(
                skill_id=skill_id,
                title=title,
                trigger=_trigger_for(title),
                procedure=_procedure_for(title),
                verification=_verification_for(title, source_episodes),
                source_episode_ids=source_ids,
                confidence=confidence,
                status=_status_for(confidence, len(source_episodes)),
            )
        )
    return skills


def _normalize(text: str) -> str:
    return " ".join(text.strip().split())


def _trigger_for(title: str) -> str:
    low = title.lower()
    if "worktree" in low:
        return "Non-trivial repository implementation or multi-file change."
    if "verification" in low:
        return "After editing code, migrations, prompts, or tests."
    if "dirty-tree" in low:
        return "Before staging, committing, or moving changes between worktrees."
    return "When the current task resembles the source episodes."


def _procedure_for(title: str) -> list[str]:
    low = title.lower()
    if "worktree" in low:
        return [
            "Inspect git status in the primary checkout.",
            "Create or use a task-specific worktree for implementation.",
            "Keep unrelated user changes out of the task diff.",
            "Merge back only after focused verification passes.",
        ]
    if "verification" in low:
        return [
            "Identify the smallest relevant verification command.",
            "Run the focused test or static check.",
            "Record exact command, result, and any skipped checks.",
        ]
    if "dirty-tree" in low:
        return [
            "List modified and untracked files.",
            "Classify files as owned by this task or unrelated.",
            "Stage and commit only owned files.",
        ]
    return ["Apply the procedure demonstrated by the supporting episodes.", "Verify before promotion."]


def _verification_for(title: str, episodes: list[Episode]) -> list[str]:
    support = len(episodes)
    completed = sum(1 for episode in episodes if episode.outcome.status == "completed")
    tested = sum(1 for episode in episodes if episode.outcome.tests_run)
    avg_process = sum(episode.labels.process_score for episode in episodes) / support
    evidence = f"Evidence: support={support}, completed={completed}, tested={tested}, avgProcessScore={avg_process:.2f}."
    if "verification" in title.lower():
        return ["A concrete test/check command is present in the final episode outcome.", evidence]
    return ["At least one source episode completed successfully.", "No high-risk failure mode contradicts the skill.", evidence]


def _confidence(episodes: list[Episode]) -> float:
    support_score = min(0.3, 0.1 * len(episodes))
    process_score = sum(episode.labels.process_score for episode in episodes) / len(episodes)
    completion_score = sum(1 for episode in episodes if episode.outcome.status == "completed") / len(episodes)
    test_score = sum(1 for episode in episodes if episode.outcome.tests_run and episode.outcome.tests_passed is not False) / len(episodes)
    failure_penalty = min(0.25, 0.05 * sum(len(episode.labels.failure_modes) for episode in episodes))
    confidence = 0.2 + support_score + 0.2 * process_score + 0.15 * completion_score + 0.1 * test_score - failure_penalty
    return round(max(0.05, min(0.95, confidence)), 3)


def _status_for(confidence: float, support: int) -> str:
    if confidence >= 0.75 and support >= 3:
        return "stable"
    if confidence >= 0.55 and support >= 2:
        return "supported"
    return "candidate"
