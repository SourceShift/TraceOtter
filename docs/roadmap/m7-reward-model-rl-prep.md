# M7: Reward Modeling & Agentic RL

## Goal

Prepare reward data and an agentic RL path (GRPO via verl) after evaluation and
on-policy distillation are stable.

## Why It Matters

RL without a stable evaluator can amplify bad behavior. TraceOtter should only
enter this phase once held-out evaluation can catch unsafe, unverified, or
low-quality actions, and once on-policy distillation (M6) has already captured
most of the cheap gains.

The 2026 framing (see [RESEARCH-2026.md](RESEARCH-2026.md)) is also different
from preference pairs alone:

- For code, **RLVR** (reward = tests pass/fail) is the de facto stage, but its
  benefit drops in multi-step agentic settings where the only signal is terminal
  success (`Agent-RLVR`, arXiv:2506.11425).
- The fix is **process / rubric / execution rewards** that score intermediate
  behavior, not just the final patch (`Rubric-Based GRM`, arXiv:2604.16335;
  `SWE-RM` execution-free reward model, arXiv:2512.21919).
- `verl` (PPO, GRPO, DAPO, async agentic RL) is the current production RL stack;
  it replaces the earlier Agent-R1 framing.

## Prerequisites

- `traceotter eval` exists, with process/trajectory scoring (M1).
- Dataset quality gates are enforced (M2).
- Train/dev/test splits are stable.
- Route and verification metrics are tracked across runs.
- On-policy distillation (M6) is in place — RL is the last, most expensive step.

## Proposed CLI

```bash
traceotter --json export-reward \
  --episodes .traceotter/local/episodes.jsonl \
  --eval .traceotter/eval/report.json \
  --out .traceotter/reward
```

Later:

```bash
traceotter --json export-verl \
  --reward .traceotter/reward/preferences.jsonl \
  --out .traceotter/verl
```

## Scope

- Build preference pairs from better/worse traces.
- Build **process/step-level reward labels** from per-step grounding,
  verification presence, and outcome — not just terminal pass/fail.
- Derive **verifiable rewards** for code episodes from recorded test outcomes.
- Use failed traces as negative examples.
- Include evaluator-derived reward signals from M1.
- Export reward-model training formats and a `verl` GRPO config.
- Document verl integration assumptions and the rubric/execution reward design.

## Output Files

```text
.traceotter/reward/
  preferences.jsonl
  reward_report.json

.traceotter/verl/
  train_config.yaml
  dataset.jsonl
```

## Acceptance Criteria

- Reward examples include positive and negative provenance.
- Failed/unsafe traces are never treated as positive imitation examples.
- Exported files are deterministic for the same input.
- Docs explain why RL is gated behind evaluation.

## Non-Goals

- No online RL against live repositories.
- No automatic model deployment.

