"""MemP-inspired procedural memory consolidation."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from .adapters import _command_family
from .models import Episode, Skill


def consolidate_skills(episodes: list[Episode], min_support: int = 2) -> list[Skill]:
    """Aggregate normalized skill candidates across distinct episodes.

    Support is the count of distinct episodes that exhibit a given
    candidate, not the raw number of candidate occurrences. The default
    ``min_support=2`` filters one-off patterns unless the caller opts in.

    Confidence is a deterministic monotonic function of support and other
    quality signals (process score, completion, test execution), capped in
    ``[0.05, 0.95]``. Template fields (trigger, procedure, verification)
    are driven by the candidate's structural category rather than keyword
    branches, so new mined phrases describe themselves rather than legacy
    fixed cases.
    """
    # Map normalized candidate phrase -> ordered set of supporting episode ids.
    grouped: dict[str, dict[str, None]] = defaultdict(dict)
    for episode in episodes:
        seen_in_episode: set[str] = set()
        for candidate in episode.labels.useful_skill_candidates:
            normalized = _normalize(candidate)
            if not normalized or normalized in seen_in_episode:
                continue
            seen_in_episode.add(normalized)
            grouped[normalized][episode.episode_id] = None

    episodes_by_id: dict[str, Episode] = {ep.episode_id: ep for ep in episodes}

    skills: list[Skill] = []
    for title in sorted(grouped):
        source_ids = sorted(grouped[title].keys())
        if len(source_ids) < min_support:
            continue
        source_episodes = [
            episodes_by_id[ep_id] for ep_id in source_ids if ep_id in episodes_by_id
        ]
        if not source_episodes:
            continue
        support = len(source_ids)
        skill_id = "skill_" + hashlib.sha256(
            (title + ",".join(source_ids)).encode("utf-8")
        ).hexdigest()[:12]
        category = _categorize(title)
        confidence = _confidence(source_episodes, support)
        skills.append(
            Skill(
                skill_id=skill_id,
                title=title,
                trigger=_trigger_for(category),
                procedure=_procedure_for(category, title, source_episodes),
                verification=_verification_for(source_episodes, support),
                source_episode_ids=source_ids,
                confidence=confidence,
                status=_status_for(confidence, support),
            )
        )
    return skills


def _normalize(text: str) -> str:
    return " ".join(text.strip().split())


def _categorize(title: str) -> str:
    """Bucket a normalized candidate phrase into a stable category.

    Categories come from the phrase's own structure (``cmd:`` prefix,
    transition markers, action-kind n-grams containing ``+``), not from
    any keyword match. This keeps template generation stable as the
    miner surfaces new phrase types.
    """
    low = title.lower()
    if low.startswith("cmd:"):
        return "verification"
    if low.startswith("recipe:"):
        return "route"
    if "search-then-edit" in low or "edit-then-test" in low or "read-then-test" in low:
        return "process_pattern"
    if "+" in low:
        return "process_pattern"
    return "general"


def _trigger_for(category: str) -> str:
    if category == "verification":
        return "After editing code or running tools, record the smallest verification command and its outcome."
    if category == "process_pattern":
        return "When the current task resembles the action sequence that produced this pattern."
    if category == "route":
        return "When the task is the kind the supporting runs were routed to this recipe for."
    return "When the current task resembles the supporting episodes."


# What each step kind asks of the agent, for procedures spelled from a pattern.
_KIND_STEPS = {
    "plan": "Plan the change before touching files.",
    "search": "Search the codebase for the code involved.",
    "read": "Read the files the change depends on.",
    "edit": "Edit the files.",
    "test": "Run the focused verification.",
    "command": "Run the shell command the step needs.",
    "orchestration": "Delegate the sub-task to an agent.",
    "artifact": "Write the artifact.",
}


def _procedure_for(category: str, title: str, episodes: list[Episode]) -> list[str]:
    """The procedure the supporting episodes show, not a fixed template."""
    if category == "verification":
        command = _commonest_command(title.split(":", 1)[1], episodes)
        run = f"Run `{command}`, or its narrowest equivalent for the change." if command else (
            "Run the focused test or static check.")
        return [run, "Record exact command, result, and any skipped checks."]
    if category == "route":
        recipe = title.split(":", 1)[1]
        steps = [f"Route the task to the `{recipe}` recipe.",
                 f"Run it with mini-ork: `mini-ork run {recipe} <kickoff.md>`."]
        order = _commonest_actor_order(episodes)
        if order:
            steps.append("Its runs went " + " -> ".join(order) + ".")
        return steps + ["Verify before promotion."]
    if category == "process_pattern":
        kinds = title.replace("-then-", "+").split("+")
        steps = [_KIND_STEPS.get(kind, f"Do the {kind} step.") for kind in kinds]
        if "test" not in kinds:
            steps.append("Verify before promotion.")
        return steps
    return [
        "Apply the procedure demonstrated by the supporting episodes.",
        "Verify before promotion.",
    ]


def _commonest_command(family: str, episodes: list[Episode]) -> str | None:
    commands = Counter(step.command.strip() for episode in episodes for step in episode.steps
                       if step.command and _command_family(step.command) == family)
    return commands.most_common(1)[0][0] if commands else None


def _commonest_actor_order(episodes: list[Episode]) -> list[str]:
    orders: Counter[tuple[str, ...]] = Counter()
    for episode in episodes:
        actors = [step.actor for step in episode.steps]
        orders[tuple(a for i, a in enumerate(actors) if i == 0 or actors[i - 1] != a)] += 1
    return list(orders.most_common(1)[0][0]) if orders else []


def _verification_for(episodes: list[Episode], support: int) -> list[str]:
    completed = sum(1 for episode in episodes if episode.outcome.status == "completed")
    tested = sum(1 for episode in episodes if episode.outcome.tests_run)
    n = support
    process_avg = (
        sum(episode.labels.process_score for episode in episodes) / n if n else 0.0
    )
    evidence = (
        f"Evidence: support={support}, completed={completed}, "
        f"tested={tested}, avgProcessScore={process_avg:.2f}."
    )
    return [
        "At least one source episode completed successfully.",
        "No high-risk failure mode contradicts the skill.",
        evidence,
    ]


def _confidence(episodes: list[Episode], support: int) -> float:
    """Confidence is a deterministic monotonic function of support.

    Each additional supporting episode adds up to ``0.1`` to a sub-score
    that itself caps at ``0.4``. Episode-level quality signals
    (process_score, completion, test execution) and a failure-mode penalty
    modulate the base. Output is clamped into ``[0.05, 0.95]``.
    """
    support_score = min(0.4, 0.1 * support)
    n = len(episodes)
    if n == 0:
        return 0.05
    process_score = sum(episode.labels.process_score for episode in episodes) / n
    completion_score = sum(
        1 for episode in episodes if episode.outcome.status == "completed"
    ) / n
    test_score = sum(
        1
        for episode in episodes
        if episode.outcome.tests_run and episode.outcome.tests_passed is not False
    ) / n
    failure_penalty = min(
        0.25, 0.05 * sum(len(episode.labels.failure_modes) for episode in episodes)
    )
    confidence = (
        0.15
        + support_score
        + 0.2 * process_score
        + 0.15 * completion_score
        + 0.1 * test_score
        - failure_penalty
    )
    return round(max(0.05, min(0.95, confidence)), 3)


def _status_for(confidence: float, support: int) -> str:
    if confidence >= 0.75 and support >= 3:
        return "stable"
    if confidence >= 0.55 and support >= 2:
        return "supported"
    return "candidate"
