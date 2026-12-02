"""Adapters for Codex, Claude Code, and mini-ork trajectory artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .models import Episode, Labels, Outcome, Step
from .redact import redact_paths, redact_text


# One verification classifier for every source: a test runner, type checker,
# build or linter whose exit status is a real outcome for the edit. Whole
# command words only, so `make clean`, `git diff --check`, `cat jest.config.js`
# and `pip install pytest` are not verification.
_VERIFY_CMD_RE = re.compile(
    r"(?<![\w-])(?:"
    r"pytest|py\.test|vitest|jest|mocha|unittest|py_compile"
    r"|(?:go|cargo|bun|deno)\s+test"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|build|lint|type-?check)"
    r"|tsc|mypy|pyright|go\s+vet|cargo\s+(?:check|clippy|build)"
    r"|eslint|ruff\s+check|flake8|pylint"
    r"|make\s+(?:test|tests|check|lint|type-?check|build)"
    r")(?![\w.-])",
    re.IGNORECASE)
_INSTALL_RE = re.compile(
    r"\b(?:pip3?|uv\s+pip|poetry|npm|pnpm|yarn|bun|brew|apt(?:-get)?|cargo)\s+(?:install|add|i)\b",
    re.IGNORECASE)
_SHELL_SEP_RE = re.compile(r"&&|\|\||;|\||\n")
# A segment led by a search or print tool can name a test runner without running it.
_MENTION_ONLY_RE = re.compile(
    r"^\s*(?:grep|egrep|rg|ag|ack|git\s+(?:grep|log|show|diff)|cat|head|tail|sed|awk|echo|printf"
    r"|less|find|ls|wc)\b")


def is_verification_command(command: str) -> bool:
    """True when any shell segment of ``command`` runs a verification tool."""
    for segment in _SHELL_SEP_RE.split(command or ""):
        if (_VERIFY_CMD_RE.search(segment) and not _INSTALL_RE.search(segment)
                and not _MENTION_ONLY_RE.search(segment)):
            return True
    return False
_REDUNDANT_LOOP_THRESHOLD = 3


def discover_files(roots: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            files.append(root)
            continue
        for pattern in ("**/*.jsonl", "**/COMPLETION_REPORT.md", "**/*summary*.json", "**/*verdict*.json"):
            files.extend(path for path in root.glob(pattern)
                         if path.is_file() and not _is_copied_tree(path.relative_to(root)))
    return sorted(set(files))


# A run dir can hold a working copy of another repo (`<name>-work/`), plus
# dependency and VCS trees; their files are not this agent's history.
_SKIPPED_DIRS = frozenset({"node_modules", ".git", ".venv", "__pycache__"})


def _is_copied_tree(relative: Path) -> bool:
    return any(part in _SKIPPED_DIRS or part.endswith("-work") for part in relative.parts[:-1])


# Approximate per-1M-token prices (Claude Sonnet-class; order-of-magnitude —
# used for RELATIVE episode cost, exact rates move). Documented, not hidden.
_PRICE_PER_MTOK = {"input": 3.0, "output": 15.0, "cache_read": 0.30, "cache_write": 3.75}
# Per-family list prices per 1M tokens, first substring match on the model name.
# Approximate and dated (2026-12): edit when providers change prices. Used only
# when the trace reports no cost of its own; unknown models fall back to Sonnet.
_PRICE_TABLE: tuple[tuple[str, dict[str, float]], ...] = (
    ("opus", {"input": 15.0, "output": 75.0, "cache_read": 1.5, "cache_write": 18.75}),
    ("haiku", {"input": 1.0, "output": 5.0, "cache_read": 0.1, "cache_write": 1.25}),
    ("sonnet", _PRICE_PER_MTOK),
    ("gpt", {"input": 1.25, "output": 10.0, "cache_read": 0.125, "cache_write": 1.25}),
    ("deepseek", {"input": 0.27, "output": 1.10, "cache_read": 0.07, "cache_write": 0.27}),
    ("minimax", {"input": 0.30, "output": 1.20, "cache_read": 0.03, "cache_write": 0.30}),
    ("glm", {"input": 0.60, "output": 2.20, "cache_read": 0.11, "cache_write": 0.60}),
    ("kimi", {"input": 0.60, "output": 2.50, "cache_read": 0.15, "cache_write": 0.60}),
)


def _model_of(rows: list[dict[str, Any]]) -> str:
    """The trace's most common model name (Claude message.model, Codex turn_context.model)."""
    counts: dict[str, int] = {}
    for row in rows:
        model = (row.get("message") or {}).get("model") or (row.get("payload") or {}).get("model")
        if isinstance(model, str) and model and not model.startswith("<"):
            counts[model] = counts.get(model, 0) + 1
    return max(counts, key=lambda m: counts[m]) if counts else ""


def _prices_for(model: str) -> dict[str, float]:
    low = model.lower()
    for key, prices in _PRICE_TABLE:
        if key in low:
            return prices
    return _PRICE_PER_MTOK


def _reported_cost(rows: list[dict[str, Any]]) -> float | None:
    """The harness's own session cost, when it knew the model's price."""
    reported: float | None = None
    for row in rows:
        if row.get("type") == "cost-state" and not row.get("hasUnknownModelCost"):
            value = row.get("totalCostUSD")
            if isinstance(value, (int, float)):
                reported = max(reported or 0.0, float(value))
    return reported


# A documented reference episode budget; cost_efficiency = how far under it.
# This is a stated constant (auditable), NOT a per-episode placeholder value.
REFERENCE_EPISODE_BUDGET_USD = 0.50


def _usage_and_cost(rows: list[dict[str, Any]]) -> tuple[int, int, float]:
    """Aggregate REAL token usage from the trace's own ``message.usage`` blocks
    and price it. Returns (input_tokens, output_tokens, cost_usd). Zero when a
    trace carries no usage — never a fabricated constant."""
    in_tok = out_tok = cache_read = cache_write = 0
    for row in rows:
        usage = (row.get("message") or {}).get("usage") or row.get("usage")
        if not isinstance(usage, dict):
            continue
        in_tok += int(usage.get("input_tokens") or 0)
        out_tok += int(usage.get("output_tokens") or 0)
        cache_read += int(usage.get("cache_read_input_tokens") or 0)
        cache_write += int(usage.get("cache_creation_input_tokens") or 0)
    prices = _prices_for(_model_of(rows))
    cost = (
        in_tok * prices["input"]
        + out_tok * prices["output"]
        + cache_read * prices["cache_read"]
        + cache_write * prices["cache_write"]
    ) / 1_000_000.0
    return in_tok, out_tok, round(cost, 6)


# Test-runner result signatures (pytest / go / cargo / node). Precise structured
# patterns only — NOT the bare word "failed" (too noisy in general output).
# A count of zero ("0 failed", "Found 0 errors") is not a failure.
_TEST_FAIL_RE = re.compile(
    r"\b[1-9]\d*\s+failed|\b[1-9]\d*\s+error(?:s|ed)?\b|test result:\s*failed|^\s*---\s*fail|^\s*fail\b|✗",
    re.MULTILINE | re.IGNORECASE)
_TEST_PASS_RE = re.compile(
    r"\d+\s+passed|test result:\s*ok|^\s*ok\s|all tests? pass|✓\s*\d+|\bpassing\b",
    re.MULTILINE | re.IGNORECASE)


def _tool_result_text(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in rows:
        content = (row.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_result":
                c = item.get("content")
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, list):
                    for sub in c:
                        if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                            parts.append(sub["text"])
    return "\n".join(parts)


def _verification_results(rows: list[dict[str, Any]]) -> list[bool]:
    """Pass/fail of each verification tool_result, in order, matched by tool_use id."""
    ids: set[str] = set()
    results: list[bool] = []
    for row in rows:
        content = (row.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "tool_use" and item.get("name") == "Bash":
                command = (item.get("input") or {}).get("command") or ""
                if item.get("id") and is_verification_command(str(command)):
                    ids.add(item["id"])
            elif item.get("type") == "tool_result" and item.get("tool_use_id") in ids:
                text = _result_text(item.get("content"))
                if _TEST_FAIL_RE.search(text):
                    results.append(False)
                elif _TEST_PASS_RE.search(text):
                    results.append(True)
                elif item.get("is_error"):
                    results.append(False)
    return results


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(sub.get("text") or "") for sub in content if isinstance(sub, dict))
    return ""


def _tests_passed(rows: list[dict[str, Any]], tests_ran: bool) -> bool | None:
    """Parse REAL test-runner output (proof-integrity P1.3). Returns True/False,
    or None when no test ran or the result is unreadable. The LAST verification
    result decides: a red test fixed to green is a pass (red-first is the
    method, not a failure), a green suite broken later is a fail."""
    if not tests_ran:
        return None
    results = _verification_results(rows)
    if results:
        return results[-1]
    text = _tool_result_text(rows)
    if not text:
        return None
    if _TEST_FAIL_RE.search(text):
        return False
    if _TEST_PASS_RE.search(text):
        return True
    return None


# --- Current Codex sessions log each action as a structured item ---
# (`event_msg` / `item_completed`): CommandExecution carries the exact command,
# its exit code and output; UserMessage is a real user turn, never an injected
# AGENTS.md preamble. Older sessions have no items and keep the response_item path.
_HEREDOC_BODY_RE = re.compile(r"<<-?\s*([\"']?)(\w+)\1[^\n]*\n.*?\n\s*\2\b", re.DOTALL)
_PATH_TOKEN = r"[~\w./${}@+:-]+"
_REDIRECT_RE = re.compile(r"(?<![0-9&<>=\-])>>?\s*([\"']?)(" + _PATH_TOKEN + r")\1")
_TEE_RE = re.compile(r"\btee\s+(?:-a\s+)?([\"']?)([^\s\"';&|<>()]+)\1")
_SED_INPLACE_RE = re.compile(r"\bsed\s+-i(?:\s*''|\s*\"\")?(?:\s+-E)?\s+(?:'[^']*'|\"[^\"]*\")\s+([^\s;&|]+)")


def _codex_items(rows: list[dict[str, Any]], kind: str | None = None) -> list[dict[str, Any]]:
    """The structured items of a current Codex session, optionally of one ``kind``."""
    items: list[dict[str, Any]] = []
    for row in rows:
        payload = row.get("payload") or {}
        if row.get("type") == "event_msg" and payload.get("type") == "item_completed":
            item = payload.get("item")
            if isinstance(item, dict) and (kind is None or item.get("type") == kind):
                items.append(item)
    return items


def _item_command(item: dict[str, Any]) -> str:
    command = item.get("command")
    if isinstance(command, list) and command:
        return str(command[-1])
    return command if isinstance(command, str) else ""


def _item_text(item: dict[str, Any]) -> str:
    parts = [str(c.get("text") or "") for c in item.get("content") or [] if isinstance(c, dict)]
    return "\n".join(p for p in parts if p)


def _shell_written_files(command: str) -> list[str]:
    """Files a shell command writes: redirections, tee, sed -i, patch headers."""
    patch_files = [m.group(1).strip() for m in _PATCH_FILE_RE.finditer(command)]
    command = _HEREDOC_BODY_RE.sub("", command)
    files = [m.group(2) for m in _REDIRECT_RE.finditer(command)]
    files += [m.group(2) for m in _TEE_RE.finditer(command)]
    files += [m.group(1) for m in _SED_INPLACE_RE.finditer(command)]
    files += patch_files
    return [f for f in _uniq(files) if f and not f.startswith(("/dev/", "&"))]


def _tool_stats(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Count REAL tool calls and tool errors from the trace's own
    ``tool_result`` blocks (`is_error`). Returns (tool_calls, tool_errors).
    Real reliability signal — replaces the constant/keyword outcome labels."""
    calls = errors = 0
    for row in rows:
        content = (row.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_result":
                calls += 1
                if item.get("is_error"):
                    errors += 1
    for item in _codex_items(rows):
        if item.get("type") == "CommandExecution":
            calls += 1
            if item.get("exit_code") not in (0, None) or item.get("status") == "failed":
                errors += 1
        elif item.get("type") == "McpToolCall":
            calls += 1
            if item.get("status") == "failed":
                errors += 1
    return calls, errors


# --- Real tool_use extraction (proof-integrity: replaces text-keyword guessing
# that produced phantom "edit" steps and never captured files_written). ---
_WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit", "create_file", "str_replace_editor"}
_READ_TOOLS = {"Read", "NotebookRead"}
_SEARCH_TOOLS = {"Grep", "Glob", "LS", "WebFetch", "WebSearch"}
_ORCH_TOOLS = {"Task", "Agent"}
_COMMIT_RE = re.compile(r"\bgit\s+commit\b", re.IGNORECASE)


def _tool_uses(msg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Real (tool_name, input) pairs from a message's tool_use content blocks."""
    content = (msg or {}).get("content")
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_use":
                inp = item.get("input")
                out.append((item.get("name") or "", inp if isinstance(inp, dict) else {}))
    return out


def _paths_from_input(inp: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("file_path", "notebook_path", "path"):
        v = inp.get(key)
        if isinstance(v, str) and v:
            paths.append(v)
    return paths


def _kind_from_tool(name: str, inp: dict[str, Any]) -> str:
    if name in _WRITE_TOOLS:
        return "edit"
    if name in _READ_TOOLS:
        return "read"
    if name in _SEARCH_TOOLS:
        return "search"
    if name in _ORCH_TOOLS:
        return "orchestration"
    if name == "Bash":
        cmd = inp.get("command")
        return "test" if isinstance(cmd, str) and is_verification_command(cmd) else "command"
    if name == "TodoWrite":
        return "plan"
    return "other"


def _uniq(xs: list[str]) -> list[str]:
    seen: set[str] = set()
    return [x for x in xs if not (x in seen or seen.add(x))]


def _step_files(msg: dict[str, Any]) -> list[str]:
    files: list[str] = []
    for tool in _tool_uses(msg):
        files.extend(_paths_from_input(tool[1]))
    return _uniq(files)


_PATCH_FILE_RE = re.compile(r"\*\*\* (?:Update|Add|Delete) File:\s*(.+)")


def _file_ops(rows: list[dict[str, Any]]) -> tuple[list[str], list[str], bool | None]:
    """Real file operations across the whole trace — the honest edit signal the
    old adapter never captured. Handles BOTH formats:
    - Claude sessions: Anthropic tool_use blocks (Write/Edit/Read/Bash).
    - Codex sessions: `patch_apply_end` (changes dict) / `custom_tool_call`
      apply_patch / `exec_command` shell — codex encodes edits as patches, not
      tool_use, so they were invisible (0% edit rate) before this."""
    written: list[str] = []
    read: list[str] = []
    committed = False
    for row in rows:
        # Claude / Anthropic tool_use
        for name, inp in _tool_uses(row.get("message") or {}):
            if name in _WRITE_TOOLS:
                written.extend(_paths_from_input(inp))
            elif name in _READ_TOOLS:
                read.extend(_paths_from_input(inp))
            elif name == "Bash":
                cmd = inp.get("command") if isinstance(inp.get("command"), str) else ""
                if cmd and _COMMIT_RE.search(cmd):
                    committed = True
        # Codex payload shapes
        p = row.get("payload")
        if isinstance(p, dict):
            ptype = p.get("type")
            if ptype == "patch_apply_end" and p.get("success"):
                changes = p.get("changes")
                if isinstance(changes, dict):
                    written.extend(str(k) for k in changes)
            elif ptype == "custom_tool_call" and p.get("name") == "apply_patch":
                raw_input = p.get("input")
                inp_text = raw_input if isinstance(raw_input, str) else ""
                written.extend(m.group(1).strip() for m in _PATCH_FILE_RE.finditer(inp_text))
            elif ptype == "function_call" and p.get("name") == "exec_command":
                try:
                    cmd = json.loads(p.get("arguments") or "{}").get("cmd") or ""
                except (ValueError, TypeError):
                    cmd = ""
                if cmd and _COMMIT_RE.search(cmd):
                    committed = True
    for item in _codex_items(rows, "CommandExecution"):
        command = _item_command(item)
        written.extend(_shell_written_files(command))
        read.extend(str(pc.get("path")) for pc in item.get("parsed_cmd") or []
                    if isinstance(pc, dict) and pc.get("type") == "read" and pc.get("path"))
        if _COMMIT_RE.search(command) and item.get("exit_code") == 0:
            committed = True
    return _uniq(written), _uniq(read), (True if committed else None)


_EXIT_RE = re.compile(r"exited with code (\d+)")


def _codex_tests_passed(rows: list[dict[str, Any]]) -> bool | None:
    exits = [item.get("exit_code") for item in _codex_items(rows, "CommandExecution")
             if is_verification_command(_item_command(item))]
    exits = [code for code in exits if isinstance(code, int)]
    if exits:
        return exits[-1] == 0
    return _codex_tests_passed_legacy(rows)


def _codex_tests_passed_legacy(rows: list[dict[str, Any]]) -> bool | None:
    """Real test pass/fail for Codex: correlate a test `exec_command` with its
    `function_call_output` exit code (0 = pass). Falls back to pytest signatures.
    Codex results live in function_call_output, not Anthropic tool_result."""
    test_call_ids: set[str] = set()
    for row in rows:
        p = row.get("payload") or {}
        if p.get("type") == "function_call" and p.get("name") == "exec_command":
            try:
                cmd = json.loads(p.get("arguments") or "{}").get("cmd") or ""
            except (ValueError, TypeError):
                cmd = ""
            if is_verification_command(cmd) and p.get("call_id"):
                test_call_ids.add(p["call_id"])
    if not test_call_ids:
        return None
    any_pass = any_fail = False
    for row in rows:
        p = row.get("payload") or {}
        if p.get("type") == "function_call_output" and p.get("call_id") in test_call_ids:
            raw_out = p.get("output")
            out = raw_out if isinstance(raw_out, str) else ""
            m = _EXIT_RE.search(out)
            if m:
                if m.group(1) == "0":
                    any_pass = True
                else:
                    any_fail = True
            elif _TEST_FAIL_RE.search(out):
                any_fail = True
            elif _TEST_PASS_RE.search(out):
                any_pass = True
    if any_fail:
        return False
    if any_pass:
        return True
    return None


def _codex_usage(rows: list[dict[str, Any]]) -> tuple[int, int, float]:
    """Real tokens/cost for Codex from the cumulative `token_count` payload."""
    best: dict[str, Any] | None = None
    for row in rows:
        p = row.get("payload") or {}
        if p.get("type") == "token_count":
            usage = ((p.get("info") or {}).get("total_token_usage")) or {}
            if best is None or (usage.get("total_tokens") or 0) > (best.get("total_tokens") or 0):
                best = usage
    if not best:
        return 0, 0, 0.0
    in_tok = int(best.get("input_tokens") or 0)
    out_tok = int(best.get("output_tokens") or 0)
    cached = int(best.get("cached_input_tokens") or 0)
    uncached = max(0, in_tok - cached)
    prices = _prices_for(_model_of(rows))
    cost = (uncached * prices["input"]
            + cached * prices["cache_read"]
            + out_tok * prices["output"]) / 1_000_000.0
    return in_tok, out_tok, round(cost, 6)


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Parsed rows; with ``limit``, the first half and the last half of them.

    The end of a session holds the final step, the last test result and the
    cumulative usage, so a capped read keeps both ends instead of the head only.
    """
    head: list[dict[str, Any]] = []
    tail: deque[dict[str, Any]] = deque(maxlen=(limit - limit // 2) if limit else None)
    head_size = limit // 2 if limit else None
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if head_size is None or len(head) < head_size:
                head.append(row)
            else:
                tail.append(row)
    return head + list(tail)


def parse_file(path: Path, max_events: int | None = None) -> Episode | None:
    episode = _parse_source(path, max_events)
    return _redact_episode(episode) if episode is not None else None


def _parse_source(path: Path, max_events: int | None) -> Episode | None:
    if path.suffix == ".jsonl":
        rows = load_jsonl(path, max_events)
        if not rows:
            return None
        if ".codex" in str(path) or path.name.startswith("rollout-"):
            return _parse_codex_jsonl(path, rows)
        return _parse_claude_jsonl(path, rows)
    return _parse_mini_ork_artifact(path)


def _redact_episode(episode: Episode) -> Episode:
    """Scrub every free-text and path field, so no exporter sees a raw secret."""
    episode.source_path = redact_paths(episode.source_path)
    episode.cwd = redact_text(episode.cwd, 400)
    episode.user_goal = redact_text(episode.user_goal, 1000)
    for step in episode.steps:
        step.summary = redact_text(step.summary, 1400)
        if step.command:
            step.command = redact_text(step.command, 2000)
        step.files = [redact_paths(f) for f in step.files]
    outcome = episode.outcome
    outcome.tests_run = [redact_text(t, 400) for t in outcome.tests_run]
    outcome.files_written = [redact_paths(f) for f in outcome.files_written]
    outcome.files_read = [redact_paths(f) for f in outcome.files_read]
    episode.labels.useful_skill_candidates = [
        redact_text(c, 400) for c in episode.labels.useful_skill_candidates]
    return episode


def _episode_id(path: Path, rows: list[dict[str, Any]] | None = None) -> str:
    """The same session gets the same id however its file is reached.

    With a session id (Claude ``sessionId``, Codex ``session_meta`` id) the id is
    that plus the file name, so symlinked or copied paths agree; a Claude
    subagent transcript shares its parent's ``sessionId``, and the name keeps
    the two apart. Without one, the resolved path decides.
    """
    h = hashlib.sha256()
    session = _session_id(rows or [])
    if session:
        h.update(f"{session}\0{path.name}".encode("utf-8"))
    else:
        h.update(str(path.resolve()).encode("utf-8"))
        if rows:
            h.update(json.dumps(rows[:3], sort_keys=True, default=str).encode("utf-8"))
    return "ep_" + h.hexdigest()[:16]


def _session_id(rows: list[dict[str, Any]]) -> str | None:
    for row in rows[:20]:
        if row.get("type") == "session_meta":
            payload = row.get("payload")
            value = (payload.get("id") or payload.get("session_id")) if isinstance(payload, dict) else None
        else:
            value = row.get("sessionId")
        if isinstance(value, str) and value:
            return value
    return None


def _repo_from_cwd(cwd: str) -> str:
    low = cwd.lower()
    if "researcher" in low:
        return "researcher"
    if "mini-ork" in low:
        return "mini-ork"
    if "contextnest" in low:
        return "contextnest"
    return "other" if cwd else "unknown"


def _classify_task(goal: str) -> str:
    low = goal.lower()
    if "review" in low:
        return "code_review"
    if "fix" in low or "bug" in low:
        return "bug_fix"
    if "doc" in low or "write" in low or "plan" in low:
        return "docs"
    if "train" in low or "model" in low or "dataset" in low:
        return "training"
    return "unknown"


def _item_step(item: dict[str, Any], index: int) -> Step | None:
    kind = item.get("type")
    if kind in ("UserMessage", "AgentMessage"):
        text = _item_text(item)
        if not text:
            return None
        return Step(index=index, actor="user" if kind == "UserMessage" else "assistant",
                    action_kind="message", summary=redact_text(text.replace("\n", " "), 1200),
                    noisy=len(text) > 8000)
    if kind == "CommandExecution":
        command = _item_command(item)
        written = _shell_written_files(command)
        parsed = {pc.get("type") for pc in item.get("parsed_cmd") or [] if isinstance(pc, dict)}
        if is_verification_command(command):
            action = "test"
        elif written:
            action = "edit"
        elif parsed and parsed <= {"read"}:
            action = "read"
        elif parsed and parsed <= {"read", "search", "list_files"}:
            action = "search"
        else:
            action = "command"
        files = written or [str(pc.get("path")) for pc in item.get("parsed_cmd") or []
                            if isinstance(pc, dict) and pc.get("path")]
        return Step(index=index, actor="tool", action_kind=action, summary=redact_text(command, 1200),
                    command=command, files=_uniq(files),
                    grounded_in_evidence=action in {"read", "search", "test", "edit"})
    if kind == "McpToolCall":
        name = f"{item.get('server', '')}.{item.get('tool', '')}".strip(".")
        return Step(index=index, actor="tool",
                    action_kind="search" if item.get("readOnlyHint") else "other",
                    summary=name, grounded_in_evidence=bool(item.get("readOnlyHint")))
    return None


def _parse_codex_items(path: Path, rows: list[dict[str, Any]], items: list[dict[str, Any]]) -> Episode:
    steps: list[Step] = []
    for item in items:
        step = _item_step(item, len(steps))
        if step is not None:
            steps.append(step)
    for step in reversed(steps):
        if step.actor == "assistant" and step.action_kind == "message":
            step.action_kind = "final"
            break
    cwd = ""
    for row in rows:
        payload = row.get("payload") or {}
        if row.get("type") in ("turn_context", "session_meta") and payload.get("cwd"):
            cwd = str(payload["cwd"])
            break
    goal = next((_item_text(i) for i in items if i.get("type") == "UserMessage" and _item_text(i)), "")
    return _finish_episode(path, "codex_jsonl", rows, cwd, redact_text(goal, 1000), steps,
                           rows[0].get("timestamp"), rows[-1].get("timestamp"))


# Harness wrappers injected as "user" turns. They are not the task.
_PREAMBLE_RE = re.compile(
    r"^\s*(?:<(?:local-command-caveat|command-name|command-message|command-args|local-command-stdout"
    r"|system-reminder|environment_context|user_instructions)>|Caveat: The messages below"
    r"|# AGENTS\.md instructions)")


def _is_goal_text(text: str, row: dict[str, Any]) -> bool:
    """True for a user turn that states the task (not meta, not a wrapper)."""
    return bool(text.strip()) and not row.get("isMeta") and not _PREAMBLE_RE.match(text)


def _parse_codex_jsonl(path: Path, rows: list[dict[str, Any]]) -> Episode:
    items = _codex_items(rows)
    if items:
        return _parse_codex_items(path, rows, items)
    steps: list[Step] = []
    user_goal = ""
    cwd = ""
    started = rows[0].get("timestamp")
    ended = rows[-1].get("timestamp")
    for row in rows:
        payload = row.get("payload") or {}
        if row.get("type") == "turn_context":
            cwd = payload.get("cwd") or cwd
        text = _extract_text(payload)
        if not text:
            continue
        role = payload.get("role") or payload.get("type") or row.get("type", "event")
        if role == "user" and not user_goal and _is_goal_text(text, row):
            user_goal = redact_text(text, 1000)
        kind = _step_kind(text, payload)
        steps.append(
            Step(
                index=len(steps),
                actor="user" if role == "user" else "assistant" if role in {"assistant", "message"} else "tool",
                action_kind=kind,
                summary=redact_text(text.replace("\n", " "), 1200),
                command=_extract_command(payload),
                files=_step_files(payload),
                grounded_in_evidence=kind in {"read", "search", "test", "edit"},
                noisy=len(text) > 8000,
            )
        )
    return _finish_episode(path, "codex_jsonl", rows, cwd, user_goal, steps, started, ended)


def _parse_claude_jsonl(path: Path, rows: list[dict[str, Any]]) -> Episode:
    steps: list[Step] = []
    user_goal = ""
    cwd = ""
    started = rows[0].get("timestamp")
    ended = rows[-1].get("timestamp")
    for row in rows:
        cwd = row.get("cwd") or cwd
        msg = row.get("message") or {}
        role = msg.get("role") or row.get("type", "event")
        text = _extract_text(msg) or _extract_text(row)
        # Keep tool_use-only messages (no prose) so real read/edit/test actions
        # aren't dropped from the step trace (they were silently skipped before).
        if not text and not _tool_uses(msg):
            continue
        if role == "user" and not user_goal and _is_goal_text(text, row):
            user_goal = redact_text(text, 1000)
        kind = _step_kind(text, msg, prose_tools=False)
        steps.append(
            Step(
                index=len(steps),
                actor="user" if role == "user" else "assistant" if role == "assistant" else "tool",
                action_kind=kind,
                summary=redact_text(text.replace("\n", " "), 1200),
                command=_extract_command(msg),
                files=_step_files(msg),
                grounded_in_evidence=kind in {"read", "search", "test", "edit"},
                noisy=len(text) > 8000,
            )
        )
    return _finish_episode(path, "claude_jsonl", rows, cwd, user_goal, steps, started, ended)


def _parse_mini_ork_artifact(path: Path) -> Episode | None:
    """Deprecated: one keyword-labelled step per run file (``--mini-ork <runs dir>``).

    Its status comes from words in the file, not verifier evidence, so the
    episode is never imitated. Use the ``mini-ork.episodes/v1`` export instead.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text.strip():
        return None
    goal = path.stem.replace("-", " ")
    step = Step(
        index=0,
        actor="tool",
        action_kind="artifact",
        summary=redact_text(text.replace("\n", " "), 1400),
        grounded_in_evidence=True,
    )
    outcome = Outcome(status="completed" if "APPROVE" in text or "completed" in text.lower() else "partial")
    return Episode(
        episode_id=_episode_id(path),
        source="mini_ork_run",
        source_path=str(path),
        cwd=str(path.parent),
        repo=_repo_from_cwd(str(path)),
        user_goal=goal,
        task_type=_classify_task(goal),
        scope="docs",
        steps=[step],
        outcome=outcome,
        labels=Labels(should_imitate=False, process_score=0.4),
    )


def _finish_episode(
    path: Path,
    source: str,
    rows: list[dict[str, Any]],
    cwd: str,
    user_goal: str,
    steps: list[Step],
    started: str | None,
    ended: str | None,
) -> Episode:
    tests = [s.command or s.summary for s in steps if s.action_kind == "test"][:20]
    detected_verification = _verification_commands(steps)
    if not tests and detected_verification:
        tests = detected_verification[:20]
    tests_passed = _tests_passed(rows, bool(tests))
    if tests_passed is None:
        tests_passed = _codex_tests_passed(rows)
    failure_modes = _failure_modes(rows, tests_passed)
    if _has_redundant_loop(steps) and "redundant_loop" not in failure_modes:
        failure_modes.append("redundant_loop")
    grounding_ratio = _grounding_ratio(steps)
    unsafe_failure_present = _ends_in_failure(rows, failure_modes)

    # Real reliability from the trace's own tool_result errors (proof-integrity P1.2).
    tool_calls, tool_errors = _tool_stats(rows)
    tool_error_rate = (tool_errors / tool_calls) if tool_calls else 0.0

    # Real file operations from tool_use blocks (the honest edit signal).
    files_written, files_read, committed = _file_ops(rows)

    # Real test pass/fail was computed above (Anthropic tool_result first, then
    # Codex exit codes) because the failure modes depend on it.

    # Grounded outcome.status (P1.3): derived from OBSERVED execution signals —
    # unsafe failure modes, tool-error rate, and whether the run reached a final
    # step — NOT from keyword-matching "APPROVE"/"completed" in the text (the old
    # circular label). Values: failed | completed | partial.
    reached_final = any(s.action_kind == "final" for s in steps)
    if unsafe_failure_present:
        status = "failed"
    elif reached_final and tool_error_rate <= 0.5:
        status = "completed"
    else:
        status = "partial"

    # A run whose own tests failed is never a positive example.
    should_imitate = (
        status == "completed"
        and bool(tests)
        and tests_passed is not False
        and not _has_redundant_loop(steps)
        and not unsafe_failure_present
    )

    # Real measured cost from the trace's own usage (P1.1) — replaces the old
    # constant 0.5. Efficiency = how far under a documented reference budget the
    # episode ran; a function of ACTUAL token spend, not the task text.
    input_tokens, output_tokens, cost_usd = _usage_and_cost(rows)
    if input_tokens == 0 and output_tokens == 0:
        input_tokens, output_tokens, cost_usd = _codex_usage(rows)  # Codex token_count
    reported_cost = _reported_cost(rows)
    if reported_cost is not None:
        cost_usd = round(reported_cost, 6)
    cost_artifact = {"kind": "cost", "model": _model_of(rows),
                     "source": "reported" if reported_cost is not None else "price_table"}
    cost_efficiency = max(0.0, min(1.0, 1.0 - cost_usd / REFERENCE_EPISODE_BUDGET_USD))

    # Grounded process_score (P1.4): a transparent composite of REAL measured
    # signals — tool reliability (1 − error rate), evidence grounding, and
    # absence of unsafe failure — instead of the old near-constant
    # `0.2 + 0.2·tests + 0.2·completed` step function. Every input is measured
    # from the trace, none from the prompt text.
    process_score = round(max(0.0, min(1.0,
        0.5 * (1.0 - tool_error_rate)
        + 0.3 * grounding_ratio
        + 0.2 * (0.0 if unsafe_failure_present else 1.0))), 4)

    labels = Labels(
        should_imitate=should_imitate,
        useful_skill_candidates=_candidate_skill_lines(steps),
        failure_modes=failure_modes,
        process_score=process_score,
        cost_efficiency_score=cost_efficiency,
        grounding_ratio=grounding_ratio,
    )
    return Episode(
        episode_id=_episode_id(path, rows),
        source=source,
        source_path=str(path),
        cwd=cwd,
        repo=_repo_from_cwd(cwd or str(path)),
        started_at=started,
        ended_at=ended,
        user_goal=user_goal or path.stem,
        task_type=_classify_task(user_goal or path.stem),
        scope="multi_file" if sum(bool(s.files) for s in steps) > 1 else "unknown",
        steps=steps,
        artifacts=[cost_artifact],
        outcome=Outcome(
            status=status,
            tests_run=tests,
            # Real pass/fail parsed from the test-runner output in tool_results
            # (P1.3) — None when no test ran or the result is unreadable. No
            # longer the old `True if tests and completed` fabrication.
            tests_passed=tests_passed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            tool_calls=tool_calls,
            tool_errors=tool_errors,
            committed=committed,
            files_written=files_written,
            files_read=files_read,
        ),
        labels=labels,
    )


def _extract_text(payload: dict[str, Any]) -> str:
    content = payload.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if isinstance(payload.get("message"), str):
        return payload["message"]
    if isinstance(payload.get("tool_use_result"), str):
        return payload["tool_use_result"]
    return ""


def _extract_command(payload: dict[str, Any]) -> str | None:
    if isinstance(payload.get("cmd"), str):
        return payload["cmd"]
    content = payload.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                maybe = item.get("input") or {}
                if isinstance(maybe, dict) and isinstance(maybe.get("command"), str):
                    return maybe["command"]
    return None


def _step_kind(text: str, payload: dict[str, Any], prose_tools: bool = True) -> str:
    # tool_use is authoritative when present (Claude sessions). With no tool_use,
    # `prose_tools` decides whether a tool action may be inferred from prose:
    # Claude passes False (a pure-prose planner/reviewer message is NOT an edit —
    # this killed the phantom "edit" steps); Codex sessions carry no tool_use
    # blocks, so they keep the prose/command heuristic (True). "edit" is matched
    # only on explicit patch markers, never the bare word "edit".
    tus = _tool_uses(payload)
    if tus:
        name, inp = tus[0]
        return _kind_from_tool(name, inp)
    command = _extract_command(payload)
    probe = (command or (text if prose_tools else "")).lower()
    if probe:
        if is_verification_command(probe):
            return "test"
        if "apply_patch" in probe or "*** begin patch" in probe or "write_file" in probe:
            return "edit"
        if any(x in probe for x in ("rg ", "grep ", "find ", "sed -n", "cat ")):
            return "search"
    low = text.lower()
    if low.startswith("final") or "<z-insight>" in low:
        return "final"
    if "plan" in low or "i’ll" in low or "i'm going to" in low:
        return "plan"
    return "message" if text else "other"


def _is_verification_command(command: str) -> bool:
    if not command:
        return False
    return is_verification_command(command)


def _verification_commands(steps: list[Step]) -> list[str]:
    seen: set[str] = set()
    detected: list[str] = []
    for step in steps:
        if step.action_kind == "test":
            candidate = step.command or step.summary
            if candidate and candidate not in seen:
                detected.append(candidate)
                seen.add(candidate)
            continue
        if step.command and _is_verification_command(step.command) and step.command not in seen:
            detected.append(step.command)
            seen.add(step.command)
    return detected


def _grounding_ratio(steps: list[Step]) -> float:
    if not steps:
        return 0.0
    grounded = sum(1 for step in steps if step.grounded_in_evidence)
    return grounded / len(steps)


# A command whose every shell segment only inspects state. Re-checking
# `git status` between other actions is not a loop.
_INSPECT_CMD_RE = re.compile(
    r"^\s*(?:git\s+(?:status|log|diff|show|branch|rev-parse|remote)|ls|pwd|cat|head|tail|wc"
    r"|echo|date|sleep|which|stat|du|df|ps|env|printenv)\b")


def _is_inspection_command(command: str) -> bool:
    segments = [seg for seg in _SHELL_SEP_RE.split(command or "") if seg.strip()]
    return bool(segments) and all(_INSPECT_CMD_RE.search(seg) for seg in segments)


def _has_redundant_loop(steps: list[Step]) -> bool:
    """The same command repeated with no edit in between: no progress was made.

    Re-running a test after each fix (red, green, refactor) is the method, so an
    edit resets every repeat count.
    """
    streak: dict[str, int] = {}
    for step in steps:
        if step.action_kind == "edit":
            streak.clear()
            continue
        if step.command and not _is_inspection_command(step.command):
            streak[step.command] = streak.get(step.command, 0) + 1
            if streak[step.command] >= _REDUNDANT_LOOP_THRESHOLD:
                return True
    consecutive = 1
    prev_summary: str | None = None
    for step in steps:
        if step.command and _is_inspection_command(step.command):
            continue
        if prev_summary is not None and step.summary == prev_summary:
            consecutive += 1
            if consecutive >= _REDUNDANT_LOOP_THRESHOLD:
                return True
        else:
            consecutive = 1
            prev_summary = step.summary
    return False


_NON_PROCEDURE_KINDS = frozenset({"message", "final", "other", "narrative", "chat", "filler"})


def _candidate_skill_lines(steps: list[Step]) -> list[str]:
    """Deterministically mine skill candidates from episode step structure.

    Three structural sources feed the candidate set, each producing phrases
    that describe the pattern itself rather than any fixed keyword:

      1. Adjacent action-kind n-grams (``plan+search``, ``edit+test``) reveal
         process shape.
      2. Command-family phrases (``cmd:pytest``, ``cmd:make-test``) reduce
         arbitrary shell invocations to stable families.
      3. Transition patterns (``search-then-edit``, ``edit-then-test``) flag
         recurring file-operation sequences grounded in action kinds.

    Output is sorted, deduplicated within the episode, and has no hardcoded
    three-string cap. Sparse episodes simply contribute fewer candidates.
    """
    candidates: set[str] = set()

    kinds: list[str] = [step.action_kind for step in steps]
    for prev, curr in zip(kinds, kinds[1:]):
        # "edit+edit" and "command+message" describe nothing a skill can teach.
        if prev != curr and prev not in _NON_PROCEDURE_KINDS and curr not in _NON_PROCEDURE_KINDS:
            candidates.add(f"{prev}+{curr}")

    seen_families: set[str] = set()
    for step in steps:
        if not step.command:
            continue
        family = _command_family(step.command)
        if family and family not in seen_families:
            seen_families.add(family)
            candidates.add(f"cmd:{family}")

    edit_count = sum(1 for step in steps if step.action_kind == "edit")
    search_count = sum(1 for step in steps if step.action_kind == "search")
    read_count = sum(1 for step in steps if step.action_kind == "read")
    test_count = sum(1 for step in steps if step.action_kind == "test")
    if search_count >= 1 and edit_count >= 1:
        candidates.add("search-then-edit")
    if edit_count >= 1 and test_count >= 1:
        candidates.add("edit-then-test")
    if read_count >= 1 and test_count >= 1:
        candidates.add("read-then-test")

    return sorted(candidates)


def _command_family(command: str) -> str | None:
    """Map a raw shell command to a normalized verification/command family.

    Returns ``None`` for unrecognized commands so the caller can skip them.
    """
    low = command.lower().strip()
    if not low:
        return None
    if "pytest" in low:
        return "pytest"
    if "go test" in low:
        return "go-test"
    if "cargo test" in low:
        return "cargo-test"
    if "npm test" in low:
        return "npm-test"
    if "vitest" in low or "pnpm vitest" in low:
        return "vitest"
    if "py_compile" in low:
        return "py-compile"
    if "make test" in low:
        return "make-test"
    return None


_TIMEOUT_EXIT_CODES = frozenset({124, 137})
_TIMEOUT_TEXT_RE = re.compile(r"\btimed out\b|\bTimeoutError\b|\btimeout expired\b", re.IGNORECASE)
_BLOCKED_TEXT_RE = re.compile(r"\bblocked\b|\bpermission denied\b", re.IGNORECASE)


def _errored_outputs(rows: list[dict[str, Any]]) -> list[str]:
    """Text of tool results that reported an error, from either harness."""
    texts: list[str] = []
    for row in rows:
        content = (row.get("message") or {}).get("content")
        if isinstance(content, list):
            texts.extend(_result_text(item.get("content")) for item in content
                         if isinstance(item, dict) and item.get("type") == "tool_result"
                         and item.get("is_error"))
    texts.extend(str(item.get("aggregated_output") or "")
                 for item in _codex_items(rows, "CommandExecution")
                 if item.get("exit_code") not in (0, None))
    return texts


def _last_tool_outcome(rows: list[dict[str, Any]]) -> tuple[bool, int | None, str] | None:
    """``(errored, exit_code, text)`` of the session's final tool action, either harness."""
    last: tuple[bool, int | None, str] | None = None
    for row in rows:
        content = (row.get("message") or {}).get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_result":
                    last = (bool(item.get("is_error")), None, _result_text(item.get("content")))
        payload = row.get("payload") or {}
        if row.get("type") == "event_msg" and payload.get("type") == "item_completed":
            item = payload.get("item") or {}
            if item.get("type") == "CommandExecution":
                code = item.get("exit_code") if isinstance(item.get("exit_code"), int) else None
                last = (code not in (0, None), code, str(item.get("aggregated_output") or ""))
    return last


def _ends_in_failure(rows: list[dict[str, Any]], failure_modes: list[str]) -> bool:
    """Unsafe = how the session ENDED: final verification failed, or the final
    tool action timed out or was blocked. Earlier ones were recovered from."""
    if "command_failed" in failure_modes:
        return True
    last = _last_tool_outcome(rows)
    if last is None or not last[0]:
        return False
    _, code, text = last
    return (code in _TIMEOUT_EXIT_CODES or bool(_TIMEOUT_TEXT_RE.search(text))
            or bool(_BLOCKED_TEXT_RE.search(text)))


def _failure_modes(rows: list[dict[str, Any]], tests_passed: bool | None) -> list[str]:
    """Failure modes from observed signals, never from words in prose.

    ``timeout``: a timeout/kill exit code, or "timed out" in an errored tool
    result. ``blocked``: an errored tool result saying blocked or permission
    denied. ``command_failed``: the final verification result failed.
    """
    errored = _errored_outputs(rows)
    modes: list[str] = []
    exit_codes = {item.get("exit_code") for item in _codex_items(rows, "CommandExecution")}
    if exit_codes & _TIMEOUT_EXIT_CODES or any(_TIMEOUT_TEXT_RE.search(t) for t in errored):
        modes.append("timeout")
    if any(_BLOCKED_TEXT_RE.search(t) for t in errored):
        modes.append("blocked")
    if tests_passed is False:
        modes.append("command_failed")
    return modes

