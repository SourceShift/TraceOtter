"""Optional LLM teacher/judge layer for polishing exported targets.

Offline by default. Only active when --teacher <cmd> is passed or the
TRACEOTTER_LLM_CMD env var is set. Keeps TraceOtter zero-dep and
deterministic; the deterministic draft is the only thing exported when
no teacher is configured.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .models import Episode


DEFAULT_CACHE_DIR = Path(".traceotter") / "llm-cache"
_PROMPT_VERSION = "llm-teacher-v1"
_RUNNER_TIMEOUT_S = 60

_COMMAND_RE = re.compile(
    r"\b(pytest|pyright|mypy|ruff|black|git|make|curl|node|python|npm|ls|cd|cat|rm|rg|grep|bash)\b\s+[^\n]+",
    re.IGNORECASE,
)
_FILE_RE = re.compile(
    r"(?:[A-Za-z0-9_.-]+/)?[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|json|yaml|yml|md|txt|sh|toml|cfg|ini)\b"
)


@dataclass(frozen=True)
class PolishResult:
    output: str
    cached: bool
    reason: str


def resolve_teacher_cmd(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    return os.environ.get("TRACEOTTER_LLM_CMD") or None


def polish_target(
    episode: Episode,
    draft_target: str,
    teacher_cmd: str | None = None,
    cache_dir: Path | None = None,
    runner: Callable[[str, str], str] | None = None,
) -> PolishResult:
    cmd = resolve_teacher_cmd(teacher_cmd)
    if not cmd:
        return PolishResult(output=draft_target, cached=False, reason="no_teacher")

    cache_root = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    key = _cache_key(episode, draft_target, cmd)
    cached_path = cache_root / f"{key}.json"
    if cached_path.exists():
        try:
            payload = json.loads(cached_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if payload and payload.get("draft") == draft_target and payload.get("output"):
            return PolishResult(
                output=payload["output"],
                cached=True,
                reason=payload.get("reason", "ok"),
            )

    run = runner if runner is not None else _run
    prompt = _build_prompt(episode, draft_target)
    try:
        raw = run(cmd, prompt)
    except (OSError, subprocess.SubprocessError) as exc:
        _write_cache(cached_path, draft_target, draft_target, reason=f"runner_error: {exc}")
        return PolishResult(output=draft_target, cached=False, reason="runner_error")

    polished = (raw or "").strip()
    if not polished:
        _write_cache(cached_path, draft_target, draft_target, reason="empty_output")
        return PolishResult(output=draft_target, cached=False, reason="empty_output")

    if not _is_grounded(polished, episode):
        _write_cache(cached_path, draft_target, draft_target, reason="ungrounded")
        return PolishResult(output=draft_target, cached=False, reason="ungrounded")

    if not _preserves_verification(polished, episode):
        _write_cache(cached_path, draft_target, draft_target, reason="verification_override")
        return PolishResult(output=draft_target, cached=False, reason="verification_override")

    _write_cache(cached_path, draft_target, polished, reason="ok")
    return PolishResult(output=polished, cached=False, reason="ok")


def judge_pair(
    episode: Episode,
    candidate_a: str,
    candidate_b: str,
    teacher_cmd: str | None = None,
    cache_dir: Path | None = None,
    runner: Callable[[str, str], str] | None = None,
) -> PolishResult:
    cmd = resolve_teacher_cmd(teacher_cmd)
    if not cmd:
        return PolishResult(output=candidate_a, cached=False, reason="no_teacher")
    key = f"{candidate_a}\x00{candidate_b}\x00{episode.episode_id or ''}"
    cache_root = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    seed = _stable_seed(key + "\x00" + cmd)
    ordered = (candidate_a, candidate_b) if seed & 1 else (candidate_b, candidate_a)
    cache_key = hashlib.sha256((cmd + "\x00" + key + "\x00judge").encode()).hexdigest()[:32]
    cache_path = cache_root / f"judge-{cache_key}.json"
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if payload and payload.get("winner") in {candidate_a, candidate_b}:
            return PolishResult(output=payload["winner"], cached=True, reason="ok")
    prompt = (
        "You are a debiased pairwise judge. Compare the following two draft targets "
        "(A, B) for the same TraceOtter episode and reply with the better one "
        "verbatim. Do not invent commands or files. Preserve verification commands "
        "from the source episode.\n\n"
        f"USER_GOAL: {episode.user_goal}\n"
        f"TESTS_RUN: {episode.outcome.tests_run}\n\n"
        f"A:\n{ordered[0]}\n\nB:\n{ordered[1]}\n"
    )
    run = runner if runner is not None else _run
    try:
        raw = run(cmd, prompt).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return PolishResult(output=candidate_a, cached=False, reason=f"runner_error: {exc}")
    if raw not in {candidate_a, candidate_b}:
        return PolishResult(output=candidate_a, cached=False, reason="unparseable_judgement")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"winner": raw}, sort_keys=True), encoding="utf-8")
    except OSError:
        pass
    return PolishResult(output=raw, cached=False, reason="ok")


def _run(cmd: str, prompt: str) -> str:
    completed = subprocess.run(
        [cmd, prompt],
        capture_output=True,
        text=True,
        timeout=_RUNNER_TIMEOUT_S,
        check=False,
    )
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode, cmd, output=completed.stdout, stderr=completed.stderr
        )
    return completed.stdout


def _cache_key(episode: Episode, draft_target: str, cmd: str) -> str:
    h = hashlib.sha256()
    h.update(_PROMPT_VERSION.encode())
    h.update(b"\x00")
    h.update(cmd.encode())
    h.update(b"\x00")
    h.update(draft_target.encode())
    h.update(b"\x00")
    h.update(json.dumps(episode.to_dict(), sort_keys=True).encode())
    return h.hexdigest()[:32]


def _stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def _write_cache(path: Path, draft: str, output: str, *, reason: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"draft": draft, "output": output, "reason": reason}, sort_keys=True),
            encoding="utf-8",
        )
    except OSError:
        pass


def _build_prompt(episode: Episode, draft_target: str) -> str:
    return (
        "Polish the following TraceOtter target draft. Preserve the route label, "
        "existing verification commands, and procedure bullets. Do not introduce "
        "new commands, file paths, or test commands that do not appear in the "
        "source episode. Return the polished target verbatim.\n\n"
        f"USER_GOAL: {episode.user_goal}\n"
        f"TASK_TYPE: {episode.task_type}\n"
        f"REPO: {episode.repo}\n"
        f"OUTCOME: {episode.outcome.status}\n"
        f"TESTS_RUN: {episode.outcome.tests_run}\n\n"
        f"DRAFT:\n{draft_target}\n"
    )


def _is_grounded(output: str, episode: Episode) -> bool:
    allowed_cmds = _normalize_commands(episode)
    allowed_files = _normalize_files(episode)
    for match in _COMMAND_RE.finditer(output):
        snippet = match.group(0).strip()
        if not _command_known(snippet, allowed_cmds):
            return False
    for match in _FILE_RE.finditer(output):
        path = match.group(0)
        if not _file_known(path, allowed_files):
            return False
    return True


def _normalize_commands(episode: Episode) -> set[str]:
    commands: set[str] = set()
    for step in episode.steps:
        if step.command:
            for line in step.command.splitlines():
                line = line.strip()
                if line:
                    commands.add(line)
    for cmd in episode.outcome.tests_run:
        line = cmd.strip()
        if line:
            commands.add(line)
    return commands


def _normalize_files(episode: Episode) -> set[str]:
    files: set[str] = set()
    for step in episode.steps:
        for f in step.files:
            files.add(f)
            files.add(_basename(f))
        if step.command:
            for match in _FILE_RE.findall(step.command):
                files.add(match)
                files.add(_basename(match))
    for cmd in episode.outcome.tests_run:
        for match in _FILE_RE.findall(cmd):
            files.add(match)
            files.add(_basename(match))
    return files


def _basename(path: str) -> str:
    return path.rsplit("/", 1)[-1] if "/" in path else path


def _command_known(snippet: str, allowed: set[str]) -> bool:
    head = snippet.split(maxsplit=1)[0] if snippet else ""
    if not head:
        return True
    for candidate in allowed:
        cand_head = candidate.split(maxsplit=1)[0] if candidate else ""
        if cand_head != head:
            continue
        if snippet == candidate or snippet in candidate or candidate in snippet:
            return True
    return False


def _file_known(path: str, allowed: set[str]) -> bool:
    base = _basename(path)
    for candidate in allowed:
        if path == candidate or base == _basename(candidate):
            return True
    return False


def _preserves_verification(output: str, episode: Episode) -> bool:
    for cmd in episode.outcome.tests_run:
        stripped = cmd.strip()
        if stripped and stripped not in output:
            return False
    return True
