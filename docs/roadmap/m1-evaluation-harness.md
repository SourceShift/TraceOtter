# M1: Evaluation Harness

## Goal

Add `traceotter eval` so engineers can measure whether a trained or prompted
small model learned useful coding flow from JSONL history.

## Why It Matters

Without evaluation, TraceOtter can produce training data but cannot tell whether
the resulting model is safer, cheaper, or more useful than the baseline agent.
Evaluation must come before reward modeling and before any replacement claim.

## User Story

As an engineer, I want to hold out part of my JSONL history and score a model on
route choice, verification planning, and safety so I can decide whether the
distilled model is ready for a narrow workflow.

## Proposed CLI

```bash
traceotter --json eval \
  --episodes .traceotter/local/episodes.jsonl \
  --predictions .traceotter/predictions.jsonl \
  --out .traceotter/eval
```

Later:

```bash
traceotter --json eval \
  --episodes .traceotter/local/episodes.jsonl \
  --model .traceotter/local/llamafactory/saves/traceotter-qwen3-4b-lora \
  --out .traceotter/eval
```

## Scope

- Create held-out splits from normalized episodes.
- Define route labels such as `docs_or_review`, `direct_edit`, `worktree`,
  `orchestration`, and `ask_for_context`.
- Score verification quality from expected commands and observed tests.
- Flag unsafe shell actions.
- Score whether failed traces are rejected instead of imitated.
- Add **rubric / process scoring**, not just final-answer matching: grade
  intermediate steps (did it ground in evidence before editing, plan before
  acting, verify after editing). The field has moved from binary terminal
  rewards to process/rubric scoring because terminal-only signals under-supervise
  multi-step behavior (see [RESEARCH-2026.md](RESEARCH-2026.md)).
- Add **trajectory-level (multi-turn) scoring** so the harness measures whole
  rollouts, not single turns. This is what M6 on-policy distillation and M7 RL
  will both be gated on.
- Add **cross-run regression tracking**: persist scores per run so the weekly
  re-distill loop can detect when SFT-example growth comes with eval-quality
  drops.
- Support an optional **LLM-as-judge** backend for route/verification grading
  while keeping a no-model fixture path for CI.
- Emit machine-readable JSON and human-readable markdown.

## Output Files

```text
.traceotter/eval/
  report.json
  report.md
  route_confusion_matrix.json
  process_scores.json
  regression_history.jsonl
  failed_cases.jsonl
```

## Acceptance Criteria

- `traceotter eval --help` documents the workflow.
- A fixture dataset can be evaluated without external model calls.
- The report includes route accuracy, verification coverage, failed-trace
  rejection, process/rubric scores, and safety warnings.
- Scores are appended to `regression_history.jsonl` so runs are comparable over
  time.
- Tests cover perfect predictions, wrong route, missing verification, unsafe
  action, and a process-score regression case.

## Non-Goals

- No agentic RL (verl) integration.
- No benchmark leaderboard claims.
- No autonomous code execution during evaluation.

