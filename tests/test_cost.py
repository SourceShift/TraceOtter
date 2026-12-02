"""Cost comes from the trace when it reports one, else from the model's own prices."""

from __future__ import annotations

import json

from traceotter.adapters import parse_file


def _claude(tmp_path, name, model, cost_state=None):
    rows = [
        {"type": "user", "message": {"role": "user", "content": "fix it"}},
        {"type": "assistant", "message": {"role": "assistant", "model": model, "content": "final: done",
                                          "usage": {"input_tokens": 1_000_000, "output_tokens": 0}}},
    ]
    if cost_state is not None:
        rows.append({"type": "cost-state", **cost_state})
    path = tmp_path / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return parse_file(path)


def test_a_reported_session_cost_wins(tmp_path):
    episode = _claude(tmp_path, "reported", "claude-sonnet-5-5",
                      {"totalCostUSD": 0.42, "hasUnknownModelCost": False})
    assert episode.outcome.cost_usd == 0.42
    assert episode.artifacts == [{"kind": "cost", "model": "claude-sonnet-5-5", "source": "reported"}]


def test_an_unknown_model_cost_falls_back_to_the_model_price(tmp_path):
    episode = _claude(tmp_path, "unknown", "MiniMax-M3",
                      {"totalCostUSD": 3.0, "hasUnknownModelCost": True})
    assert episode.outcome.cost_usd == 0.30  # 1M input tokens at MiniMax rates, not Sonnet's 3.00
    assert episode.artifacts[0]["source"] == "price_table"


def test_each_model_family_is_priced_by_its_own_rates(tmp_path):
    assert _claude(tmp_path, "opus", "claude-opus-5-5").outcome.cost_usd == 15.0
    assert _claude(tmp_path, "sonnet", "claude-sonnet-5-5").outcome.cost_usd == 3.0
    assert _claude(tmp_path, "deepseek", "deepseek-v4-flash").outcome.cost_usd == 0.27


def test_codex_tokens_are_priced_by_the_codex_model(tmp_path):
    rows = [
        {"type": "turn_context", "payload": {"cwd": "/w", "model": "gpt-6.2-astra"}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
            "input_tokens": 1_000_000, "cached_input_tokens": 0, "output_tokens": 0, "total_tokens": 1_000_000}}}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "fix it"}]}},
    ]
    path = tmp_path / "rollout-cost.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert parse_file(path).outcome.cost_usd == 1.25
