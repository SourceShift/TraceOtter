"""Adapter for mini-ork's ``mini-ork.episodes/v1`` export.

mini-ork writes one JSONL record per run (``mini-ork traceotter export``). Each
record carries the run's goal, the per-node transcripts, the diff, and labels
derived from verifier evidence, so episodes built here take their outcome and
``should_imitate`` from what mini-ork verified, never from keywords in a file.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .adapters import (
    REFERENCE_EPISODE_BUDGET_USD,
    _READ_TOOLS,
    _WRITE_TOOLS,
    _candidate_skill_lines,
    _classify_task,
    _grounding_ratio,
    _kind_from_tool,
    _paths_from_input,
    _uniq,
)
from .models import Episode, Labels, Outcome, Step

EXPORT_SCHEMA = "mini-ork.episodes/v1"
MINI_ORK_URL = "https://github.com/SourceShift/mini-ork"

# mini-ork task classes that are implementation work under TraceOtter's names.
_TASK_TYPES = {"code_fix": "code_fix", "framework_edit": "implementation", "bug_fix": "bug_fix"}
# mini-ork's probe scorer runs each apply-gate arm under a copied recipe
# ``<recipe>__probe_<pid>_<idx>``; exports before the ``probe`` field only show the name.
_PROBE_RECIPE_RE = re.compile(r"__probe_\d+_\d+$")
_TEST_VERIFIER_HINTS = ("test", "spec")
# A node's role as a step kind, for nodes exported without a transcript.
_NODE_KINDS = {"classifier": "plan", "planner": "plan", "researcher": "search", "implementer": "edit",
               "reviewer": "read", "verifier": "test"}


def is_mini_ork_export(path: Path) -> bool:
    """True when ``path`` is a JSONL file whose first record declares the v1 schema."""
    if path.suffix != ".jsonl" or not path.is_file():
        return False
    try:
        with path.open(encoding="utf-8") as handle:
            first = handle.readline()
        return json.loads(first).get("schema") == EXPORT_SCHEMA
    except (OSError, ValueError, AttributeError):
        return False


def _records(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record.get("schema") == EXPORT_SCHEMA and record.get("run_id"):
                    yield record


def export_producer(path: Path) -> dict[str, Any]:
    """Who labelled an export: the manifest's ``producer`` when it has one."""
    producer: dict[str, Any] = {"name": "mini-ork", "version": None, "url": MINI_ORK_URL}
    try:
        manifest = json.loads(Path(str(path) + ".manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return producer
    declared = manifest.get("producer") if isinstance(manifest, dict) else None
    if isinstance(declared, dict) and declared.get("name") == "mini-ork":
        producer["version"] = declared.get("version")
    return producer


def covered_session_ids(paths: list[Path]) -> set[str]:
    """Agent session ids the exports already hold, one per node that ran in a session.

    A mini-ork lane's Claude Code session is also written under
    ``~/.claude/projects``; ingesting both would count that node's work twice.
    """
    ids: set[str] = set()
    for path in paths:
        for record in _records(path):
            for node in record.get("nodes") or []:
                session = node.get("session_id")
                if isinstance(session, str) and session:
                    ids.add(session)
    return ids


def parse_mini_ork_export(path: Path) -> list[Episode]:
    """One episode per run record; records with another schema are skipped."""
    return [episode_from_record(record, path) for record in _records(path)]


def _node_step(index: int, node: dict[str, Any], diff_files: list[str],
               verifiers: list[dict[str, Any]]) -> Step | None:
    """One step for a node that ran but left no transcript, from its own record."""
    node_type = node.get("node_type")
    if not node_type:
        return None
    status = str(node.get("status") or "unknown")
    kind = _NODE_KINDS.get(str(node_type), "other")
    summary = f"{node_type} {status}"
    files: list[str] = []
    if kind == "edit" and diff_files:
        files = diff_files
        summary += ": " + ", ".join(diff_files[:5])
    elif kind == "test" and verifiers:
        summary += ": " + ", ".join(f"{v.get('name')} {v.get('verdict')}" for v in verifiers[:6])
    return Step(index=index, actor=str(node_type), action_kind=kind, summary=summary, files=files,
                grounded_in_evidence=status == "success")


def _transcript_steps(nodes: list[dict[str, Any]], diff_files: list[str] | None = None,
                      verifiers: list[dict[str, Any]] | None = None) -> tuple[list[Step], dict[str, Any]]:
    steps: list[Step] = []
    stats: dict[str, Any] = {"tool_calls": 0, "tool_errors": 0, "written": [], "read": []}
    for node in nodes:
        actor = str(node.get("node_id") or node.get("node_type") or "agent")
        if not node.get("transcript"):
            # Many runs keep only node records. The node still ran, and its
            # status, the diff and the verifier verdicts say what it did.
            step = _node_step(len(steps), node, diff_files or [], verifiers or [])
            if step is not None:
                steps.append(step)
            continue
        for message in node.get("transcript") or []:
            for block in message.get("blocks") or []:
                kind = block.get("type")
                if kind == "tool_use":
                    name = str(block.get("name") or "")
                    raw_input = block.get("input")
                    inp = raw_input if isinstance(raw_input, dict) else {}
                    files = _paths_from_input(inp)
                    command = inp.get("command") if isinstance(inp.get("command"), str) else None
                    stats["tool_calls"] += 1
                    if name in _WRITE_TOOLS:
                        stats["written"].extend(files)
                    elif name in _READ_TOOLS:
                        stats["read"].extend(files)
                    steps.append(Step(index=len(steps), actor=actor, action_kind=_kind_from_tool(name, inp),
                                      summary=command or name, command=command, files=files,
                                      grounded_in_evidence=True))
                elif kind == "tool_result":
                    if block.get("is_error"):
                        stats["tool_errors"] += 1
                elif kind == "text" and str(block.get("text") or "").strip():
                    steps.append(Step(index=len(steps), actor=actor, action_kind="message",
                                      summary=str(block["text"])[:1400]))
    for step in reversed(steps):
        if step.action_kind == "message":
            step.action_kind = "final"
            break
    return steps, stats


def _tests_passed(verifiers: list[dict[str, Any]]) -> bool | None:
    verdicts = [str(v.get("verdict") or "").lower() for v in verifiers
                if any(hint in str(v.get("name") or "").lower() for hint in _TEST_VERIFIER_HINTS)]
    if "fail" in verdicts:
        return False
    if "pass" in verdicts:
        return True
    return None


def _diff_files(diff: str) -> list[str]:
    return [line[6:].strip() for line in (diff or "").splitlines() if line.startswith("+++ b/")]


def episode_from_record(record: dict[str, Any], path: Path) -> Episode:
    """Map one ``mini-ork.episodes/v1`` record to an episode."""
    run_id = str(record["run_id"])
    verifiers = record.get("verifiers") or []
    steps, stats = _transcript_steps(record.get("nodes") or [], _diff_files(record.get("diff") or ""), verifiers)
    recipe = str(record.get("recipe") or "")
    probe = record.get("probe") or ({"base_recipe": _PROBE_RECIPE_RE.sub("", recipe)}
                                    if _PROBE_RECIPE_RE.search(recipe) else None)
    # A probe arm measures a candidate prompt on a frozen task; it teaches
    # nothing about routing real work, so it is neither imitated nor mined.
    candidates = [] if probe else (
        _candidate_skill_lines(steps) + ([f"recipe:{recipe}"] if recipe else []))
    label = record.get("label") or {}
    run_verdict = str((record.get("run_verdict") or {}).get("verdict") or "").lower()
    if label.get("imitate") or run_verdict == "pass":
        status = "completed"
    elif label.get("negative") or run_verdict == "fail":
        status = "failed"
    else:
        status = "partial"
    cost = float(record.get("cost_usd") or 0.0)
    rewards = [float(n["process_reward"]) for n in record.get("nodes") or []
               if isinstance(n.get("process_reward"), (int, float))]
    goal = str(record.get("goal") or "")
    task_class = str(record.get("task_class") or "")
    failure_modes = ["evidence_contradicted"] if record.get("evidence") == "contradicted" else []
    return Episode(
        episode_id="mo_" + hashlib.sha256(run_id.encode()).hexdigest()[:16],
        source="mini_ork_run",
        source_path=f"{path.name}#{run_id}",
        repo=str(record.get("target_repo") or "unknown"),
        started_at=record.get("created_at"),
        ended_at=record.get("ended_at"),
        user_goal=goal[:1000],
        task_type=_TASK_TYPES.get(task_class) or _classify_task(goal),
        scope="multi_file" if len(_diff_files(record.get("diff") or "")) > 1 else "unknown",
        steps=steps,
        outcome=Outcome(
            status=status,
            tests_run=[str(v.get("name")) for v in verifiers if v.get("name")],
            tests_passed=_tests_passed(verifiers),
            input_tokens=int(record.get("input_tokens") or 0),
            output_tokens=int(record.get("output_tokens") or 0),
            cost_usd=cost,
            tool_calls=stats["tool_calls"],
            tool_errors=stats["tool_errors"],
            files_written=_uniq(stats["written"] + _diff_files(record.get("diff") or "")),
            files_read=_uniq(stats["read"]),
        ),
        labels=Labels(
            should_imitate=bool(label.get("imitate")) and not probe,
            failure_modes=failure_modes,
            useful_skill_candidates=candidates,
            process_score=round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
            cost_efficiency_score=max(0.0, min(1.0, 1.0 - cost / REFERENCE_EPISODE_BUDGET_USD)),
            grounding_ratio=_grounding_ratio(steps),
        ),
        artifacts=[{"kind": "probe", "baseRecipe": probe.get("base_recipe")}] if probe else [],
    )
