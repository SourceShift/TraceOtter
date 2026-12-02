# TraceOtter Roadmap

TraceOtter's roadmap is ordered around the shortest path from private JSONL
history to a useful small coding model.

The rule is unchanged: **improve data quality and evaluation before adding larger
models or reinforcement learning.** What changed in this revision is the middle
of the path. A June 2026 research sweep (Perplexity + the libwit arXiv corpus)
showed that plain off-policy SFT is no longer the frontier for small coding
agents. The field moved to **on-policy distillation** (on-policy sampling with a
dense per-token teacher reward) and **verifiable / process rewards**. TraceOtter
already owns the hardest input both need — real teacher trajectories — so the
roadmap now makes that explicit.

See [RESEARCH-2026.md](RESEARCH-2026.md) for the grounding, citations, and the
reasoning behind each change, and [REVIEW-2026.md](REVIEW-2026.md) for a
research-grounded critique of what the current implementation got wrong (after
running on real history) and the prioritized fix plan.

## Milestones

Status as of 2026-12. Open work is tracked in [2026-12-improvements.md](2026-12-improvements.md).

| Milestone | Status | Purpose |
| --- | --- | --- |
| M0: Distillation Bootstrap | Done | Convert JSONL history into normalized episodes, procedural skills, and LLaMA-Factory SFT artifacts. |
| M1: Evaluation Harness | Done (`eval`) | Measure route, verification, and safety on held-out episodes, with rubric/process scoring and cross-run regression tracking. |
| M2: Dataset Quality Gates | Done (`quality`) | Prevent secrets, failed workflows, duplicates, and low-quality traces from entering training; validate against the ADP schema. |
| M3: Training Automation | Done (`train`) | Make the path from exported dataset to first LoRA run reproducible (LLaMA-Factory SFT/DPO). |
| M4: Public Bootstrap Mixer | Done (`mix`) | Mix local traces with the now-released ADP (~1.3M) and Open-SWE-Traces (~207K) corpora while preserving provenance and weights. |
| M5: Richer & Teacher-Graded Targets | Done (`export-targets`) | Move beyond route/procedure/verification into tool choice, recovery, review, and patch planning. |
| M6: On-Policy Distillation | Export done (`distill-onpolicy` writes prompts + TRL config; training runs in TRL) | Train the student on its own sampled trajectories with a frozen teacher grading each token. The dense-reward, on-policy bridge between SFT and RL. |
| M7: Reward Modeling & Agentic RL | Partly (`export-reward` writes reward + verl artifacts; no GRPO run yet) | Add process/rubric/execution rewards and GRPO via verl, only after evaluation is stable. |
| M8: OSS Readiness | Done (CI, CONTRIBUTING, SECURITY, PRIVACY, `examples/`) | Add CI, contribution docs, privacy guidance, and sanitized examples. |

## Detailed Tasks

- [M1: Evaluation Harness](m1-evaluation-harness.md)
- [M2: Dataset Quality Gates](m2-dataset-quality-gates.md)
- [M3: Training Automation](m3-training-automation.md)
- [M4: Public Bootstrap Mixer](m4-public-bootstrap-mixer.md)
- [M5: Richer & Teacher-Graded Targets](m5-richer-distillation-targets.md)
- [M6: On-Policy Distillation](m6-on-policy-distillation.md)
- [M7: Reward Modeling & Agentic RL](m7-reward-model-rl-prep.md)
- [M8: OSS Readiness](m8-oss-readiness.md)

## The Self-Improving Loop

The end state is not a one-shot training run but a closed loop. Each new week of
coding history becomes evaluation data, training data, and on-policy distillation
prompts; the evaluator decides whether the new model is promoted.

```mermaid
flowchart LR
    H["JSONL history<br/>(Codex / Claude / mini-ork)"] --> N["Normalize + quality-gate<br/>(M0, M2)"]
    N --> S["Consolidate skills<br/>(M0, richer in M5)"]
    N --> T["Train student<br/>SFT/DPO (M3)"]
    T --> O["On-policy distillation<br/>(M6)"]
    O --> E["Evaluate held-out<br/>route / verify / safety (M1)"]
    E -->|"regression?"| T
    E -->|"clean + gated"| R["Reward modeling & RL<br/>(M7)"]
    E -.promote.-> H
```

## Priority Order

1. Build `traceotter eval` (M1) — nothing else can be trusted without it.
2. Add dataset quality gates, ADP-schema validation, and train/dev/test splits (M2).
3. Add `traceotter train` around LLaMA-Factory (M3).
4. Add public-data mixing once local data quality is measurable (M4).
5. Add richer, teacher-graded targets (M5).
6. Add on-policy distillation as the dense-reward bridge before full RL (M6).
7. Add reward modeling and agentic RL only after held-out evaluation catches bad
   behavior (M7).

## Definition of Productive

TraceOtter is productive when an engineer can run:

```bash
traceotter --json distill --jsonl /path/to/history --out .traceotter/local
traceotter --json eval --episodes .traceotter/local/episodes.jsonl \
  --predictions .traceotter/predictions.jsonl --out .traceotter/eval
traceotter --json train --dataset .traceotter/local/llamafactory
traceotter --json distill-onpolicy --episodes .traceotter/local/episodes.jsonl \
  --student .traceotter/local/llamafactory/saves/traceotter-qwen3-4b-lora --teacher Qwen/Qwen3-Coder-Next \
  --out .traceotter/onpolicy --dry-run
```

and get:

- a reviewed, schema-valid SFT dataset;
- clear quality warnings;
- a reproducible training command;
- held-out evaluation scores with cross-run regression tracking;
- an on-policy distillation plan that improves the student on its own mistakes;
- a model that helps with route choice, verification planning, and procedural
  coding flow before it attempts autonomous patching.
