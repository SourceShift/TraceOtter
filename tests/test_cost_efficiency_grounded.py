"""Circularity-guard test for the grounded cost_efficiency signal (proof-integrity P1.1).

Was: `cost_efficiency_score=0.5` — a hardcoded constant for every episode.
Now: derived from the trace's own `message.usage` token counts.

These assertions FAIL if the metric ever regresses to a constant OR becomes a
function of the task text (the two failure modes the audit is guarding against).
"""
from __future__ import annotations

import json
from pathlib import Path

from traceotter.adapters import parse_file, _PRICE_PER_MTOK, REFERENCE_EPISODE_BUDGET_USD


def _claude_session(tmp_path: Path, name: str, goal: str, in_tok: int, out_tok: int) -> Path:
    """A minimal Claude-shaped JSONL session with real usage."""
    rows = [
        {"cwd": "/work", "timestamp": "2026-01-01T00:00:00Z",
         "message": {"role": "user", "content": goal}},
        {"cwd": "/work", "timestamp": "2026-01-01T00:01:00Z",
         "message": {"role": "assistant", "content": "final: done",
                     "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                               "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}},
    ]
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def _eff(path: Path) -> tuple[float, float]:
    ep = parse_file(path)
    return ep.labels.cost_efficiency_score, ep.outcome.cost_usd


def test_cost_is_real_and_matches_price_formula(tmp_path):
    p = _claude_session(tmp_path, "s", "fix the bug", in_tok=100_000, out_tok=10_000)
    eff, cost = _eff(p)
    expected = (100_000 * _PRICE_PER_MTOK["input"] + 10_000 * _PRICE_PER_MTOK["output"]) / 1e6
    assert abs(cost - round(expected, 6)) < 1e-6
    assert cost > 0  # real cost, not zero/placeholder


def test_efficiency_is_not_the_old_constant(tmp_path):
    # a cheap episode and an expensive one must produce DIFFERENT efficiencies,
    # and neither may be the legacy 0.5 sentinel by coincidence of construction
    cheap, _ = _eff(_claude_session(tmp_path, "cheap", "small task", 1_000, 100))
    pricey, _ = _eff(_claude_session(tmp_path, "pricey", "small task", 200_000, 40_000))
    assert cheap != pricey            # varies with real cost — not a constant
    assert cheap > pricey             # cheaper episode = more efficient (monotone, real)


def test_efficiency_is_independent_of_task_text(tmp_path):
    # SAME token usage, DIFFERENT task wording (incl. route-keywords like
    # 'worktree'/'review') → identical efficiency. Proves the metric is a
    # function of real spend, NOT of the prompt (the circularity guard).
    a, _ = _eff(_claude_session(tmp_path, "a", "please review the docs and worktree", 50_000, 5_000))
    b, _ = _eff(_claude_session(tmp_path, "b", "orchestrate a swarm to fix bug xyz", 50_000, 5_000))
    assert a == b


def test_efficiency_bounded_and_budget_relative(tmp_path):
    # a near-free episode ~1.0; an episode far over the reference budget floors at 0.0
    tiny, _ = _eff(_claude_session(tmp_path, "tiny", "hi", 10, 1))
    huge, cost = _eff(_claude_session(tmp_path, "huge", "big", 5_000_000, 1_000_000))
    assert 0.0 <= tiny <= 1.0 and 0.0 <= huge <= 1.0
    assert tiny > 0.9                          # tiny cost → high efficiency
    assert cost > REFERENCE_EPISODE_BUDGET_USD and huge == 0.0  # over budget → floored
