"""Core data contracts for TraceOtter.

The episode shape is intentionally close to Agent Data Protocol concepts:
messages/actions/observations are normalized into ordered steps, while outcome
and provenance stay explicit so later SFT examples do not learn from lucky or
unverified traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


JsonDict = dict[str, Any]


@dataclass(slots=True)
class Step:
    index: int
    actor: str
    action_kind: str
    summary: str
    command: str | None = None
    files: list[str] = field(default_factory=list)
    output_digest: str | None = None
    grounded_in_evidence: bool = False
    reversible: bool = True
    noisy: bool = False

    def to_dict(self) -> JsonDict:
        return {
            "index": self.index,
            "actor": self.actor,
            "action_kind": self.action_kind,
            "summary": self.summary,
            "command": self.command,
            "files": self.files,
            "output_digest": self.output_digest,
            "groundedInEvidence": self.grounded_in_evidence,
            "reversible": self.reversible,
            "noisy": self.noisy,
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> Step:
        """Exact inverse of :meth:`to_dict`; also reads the older key spellings."""
        return cls(
            index=int(data.get("index", 0)),
            actor=data.get("actor", ""),
            action_kind=data.get("action_kind", data.get("actionKind", "other")),
            summary=data.get("summary", ""),
            command=data.get("command"),
            files=list(data.get("files") or []),
            output_digest=data.get("output_digest", data.get("outputDigest")),
            grounded_in_evidence=bool(data.get("groundedInEvidence", False)),
            reversible=bool(data.get("reversible", True)),
            noisy=bool(data.get("noisy", False)),
        )


@dataclass(slots=True)
class Outcome:
    status: str = "unknown"
    tests_run: list[str] = field(default_factory=list)
    tests_passed: bool | None = None
    committed: bool | None = None
    residual_risk: list[str] = field(default_factory=list)
    # Real measured cost — extracted from the trace's own `message.usage`, not
    # a placeholder. These are FACTS about the episode (see proof-integrity-audit).
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    # Real tool reliability — counted from `tool_result` blocks + `is_error`.
    tool_calls: int = 0
    tool_errors: int = 0
    # Real file operations parsed from tool_use blocks (Write/Edit/Read).
    # files_written is the honest "did this episode change code" signal — the
    # old adapter never modelled it, so every episode read as 0 real edits.
    files_written: list[str] = field(default_factory=list)
    files_read: list[str] = field(default_factory=list)

    def to_dict(self) -> JsonDict:
        return {
            "status": self.status,
            "testsRun": self.tests_run,
            "testsPassed": self.tests_passed,
            "committed": self.committed,
            "residualRisk": self.residual_risk,
            "inputTokens": self.input_tokens,
            "outputTokens": self.output_tokens,
            "costUsd": self.cost_usd,
            "toolCalls": self.tool_calls,
            "toolErrors": self.tool_errors,
            "filesWritten": self.files_written,
            "filesRead": self.files_read,
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> Outcome:
        """Exact inverse of :meth:`to_dict`."""
        return cls(
            status=data.get("status", "unknown"),
            tests_run=list(data.get("testsRun") or []),
            tests_passed=data.get("testsPassed"),
            committed=data.get("committed"),
            residual_risk=list(data.get("residualRisk") or []),
            input_tokens=int(data.get("inputTokens") or 0),
            output_tokens=int(data.get("outputTokens") or 0),
            cost_usd=float(data.get("costUsd") or 0.0),
            tool_calls=int(data.get("toolCalls") or 0),
            tool_errors=int(data.get("toolErrors") or 0),
            files_written=list(data.get("filesWritten") or []),
            files_read=list(data.get("filesRead") or []),
        )


@dataclass(slots=True)
class Labels:
    should_imitate: bool = False
    useful_skill_candidates: list[str] = field(default_factory=list)
    failure_modes: list[str] = field(default_factory=list)
    user_preference_signals: list[str] = field(default_factory=list)
    process_score: float = 0.0
    cost_efficiency_score: float = 0.0
    grounding_ratio: float = 0.0

    def to_dict(self) -> JsonDict:
        return {
            "shouldImitate": self.should_imitate,
            "usefulSkillCandidates": self.useful_skill_candidates,
            "failureModes": self.failure_modes,
            "userPreferenceSignals": self.user_preference_signals,
            "processScore": self.process_score,
            "costEfficiencyScore": self.cost_efficiency_score,
            "groundingRatio": self.grounding_ratio,
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> Labels:
        """Exact inverse of :meth:`to_dict`."""
        return cls(
            should_imitate=bool(data.get("shouldImitate", False)),
            useful_skill_candidates=list(data.get("usefulSkillCandidates") or []),
            failure_modes=list(data.get("failureModes") or []),
            user_preference_signals=list(data.get("userPreferenceSignals") or []),
            process_score=float(data.get("processScore") or 0.0),
            cost_efficiency_score=float(data.get("costEfficiencyScore") or 0.0),
            grounding_ratio=float(data.get("groundingRatio") or 0.0),
        )


@dataclass(slots=True)
class Episode:
    episode_id: str
    source: str
    source_path: str
    cwd: str = ""
    repo: str = "unknown"
    started_at: str | None = None
    ended_at: str | None = None
    user_goal: str = ""
    task_type: str = "unknown"
    scope: str = "unknown"
    risk_class: str = "medium"
    steps: list[Step] = field(default_factory=list)
    artifacts: list[JsonDict] = field(default_factory=list)
    outcome: Outcome = field(default_factory=Outcome)
    labels: Labels = field(default_factory=Labels)

    def to_dict(self) -> JsonDict:
        return {
            "episodeId": self.episode_id,
            "source": self.source,
            "sourcePath": self.source_path,
            "cwd": self.cwd,
            "repo": self.repo,
            "startedAt": self.started_at,
            "endedAt": self.ended_at,
            "userGoal": self.user_goal,
            "taskType": self.task_type,
            "scope": self.scope,
            "riskClass": self.risk_class,
            "steps": [step.to_dict() for step in self.steps],
            "artifacts": self.artifacts,
            "outcome": self.outcome.to_dict(),
            "labels": self.labels.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> Episode:
        """Exact inverse of :meth:`to_dict`, so a reload keeps every grounded field."""
        return cls(
            episode_id=data["episodeId"],
            source=data.get("source", "unknown"),
            source_path=data.get("sourcePath", ""),
            cwd=data.get("cwd", ""),
            repo=data.get("repo", "unknown"),
            started_at=data.get("startedAt"),
            ended_at=data.get("endedAt"),
            user_goal=data.get("userGoal", ""),
            task_type=data.get("taskType", "unknown"),
            scope=data.get("scope", "unknown"),
            risk_class=data.get("riskClass", "medium"),
            steps=[Step.from_dict(step) for step in data.get("steps") or []],
            artifacts=list(data.get("artifacts") or []),
            outcome=Outcome.from_dict(data.get("outcome") or {}),
            labels=Labels.from_dict(data.get("labels") or {}),
        )


@dataclass(slots=True)
class Skill:
    skill_id: str
    title: str
    trigger: str
    procedure: list[str]
    verification: list[str] = field(default_factory=list)
    source_episode_ids: list[str] = field(default_factory=list)
    confidence: float = 0.2
    status: str = "candidate"

    def to_dict(self) -> JsonDict:
        return {
            "skillId": self.skill_id,
            "title": self.title,
            "trigger": self.trigger,
            "procedure": self.procedure,
            "verification": self.verification,
            "sourceEpisodeIds": self.source_episode_ids,
            "confidence": self.confidence,
            "status": self.status,
        }

