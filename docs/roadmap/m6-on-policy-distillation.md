# M6: On-Policy Distillation

## Goal

Add `traceotter distill-onpolicy` so a small TraceOtter student can be trained on
its *own* sampled trajectories, with a frozen teacher grading each token, instead
of only imitating static off-policy SFT examples.

## Why It Matters

This is the milestone that closes TraceOtter's biggest gap relative to current
research. See [RESEARCH-2026.md](RESEARCH-2026.md) for the full grounding.

Off-policy SFT (M0/M5) teaches the student in states the teacher visited. The
small model then makes early mistakes the teacher never makes, drifts into unseen
states, and cannot recover — the compounding-error problem that specifically
hurts small coding agents on long, multi-step tasks.

On-policy distillation (OPD) keeps the cheapness of distillation (a dense,
per-token reward) while removing the exposure bias (the student trains on its own
rollouts). The Qwen3 Technical Report (Table 21) and Thinking Machines report OPD
matching or beating RL at roughly **1/10 the compute**, and OPD is the strongest
known tool for **continual learning without catastrophic forgetting** — which is
exactly what TraceOtter's weekly re-distill loop needs.

| Method | Sampling | Reward signal |
| --- | --- | --- |
| Supervised finetuning (M0) | off-policy | dense |
| Reinforcement learning (M7) | on-policy | sparse |
| On-policy distillation (this milestone) | on-policy | dense |

## TraceOtter Already Owns the Hard Input

OPD needs three things: a student, a teacher, and a stream of prompts. TraceOtter
already produces all three:

- **Student** — the LoRA model trained in M3.
- **Teacher** — a frozen stronger model. The Codex/Claude trajectories TraceOtter
  ingests are literally teacher rollouts; the same frontier model (or a strong
  open teacher such as Qwen3-Coder-480B / GLM-5.2) can grade student tokens.
- **Prompts** — the `user_goal` + context from normalized episodes.

## Prerequisites

- M1 evaluation harness exists (OPD must be gated by held-out eval).
- M2 quality gates produce clean, schema-valid episodes.
- M3 produces a trained student checkpoint to start from.
- A teacher endpoint exposing token log-probabilities (`compute_logprobs`).

## Proposed CLI

Export OPD prompts and config (no GPU work):

```bash
traceotter --json distill-onpolicy \
  --episodes .traceotter/local/episodes.jsonl \
  --student .traceotter/local/llamafactory/saves/traceotter-qwen3-4b-lora \
  --teacher Qwen/Qwen3-Coder-Next \
  --out .traceotter/onpolicy \
  --dry-run
```

Emit a TRL-ready on-policy distillation run:

```bash
traceotter --json distill-onpolicy \
  --episodes .traceotter/local/episodes.jsonl \
  --student .traceotter/local/llamafactory/saves/traceotter-qwen3-4b-lora \
  --teacher Qwen/Qwen3-Coder-Next \
  --out .traceotter/onpolicy
```

## Scope

- Build an OPD prompt set from normalized episodes (goal + context, not the
  teacher's answer — the student must generate its own rollout).
- Emit a config for a TRL-based on-policy distillation trainer (reverse-KL
  per-token loss). LLaMA-Factory remains the SFT/DPO path; OPD lives in TRL.
- Record teacher, student, prompt count, loss type, and git commit under
  `.traceotter/runs/`.
- Keep prompts provenance-labeled and quality-gated (reuse M2).
- Document the continual-learning loop: fine-tune on new traces, then OPD against
  the previous checkpoint to recover behavior without forgetting.

## Output Files

```text
.traceotter/onpolicy/
  prompts.jsonl
  opd_config.yaml
  metadata.json
```

## Acceptance Criteria

- `--dry-run` produces prompts + config without GPU work or teacher calls.
- Prompts contain the task and context but never leak the teacher's target
  answer.
- A fixture run exports a non-empty prompt set and a valid TRL config.
- Docs explain the SFT -> OPD -> RL ordering and why OPD precedes full RL.
- Tests cover prompt construction, target-leakage avoidance, and dry-run config.

## Non-Goals

- No GPU training orchestration inside TraceOtter.
- No teacher hosting; TraceOtter emits config and prompts, the user runs TRL.
- No full RL — that remains M7, gated behind a stable evaluator and reward model.
