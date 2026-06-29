# M5: Richer & Teacher-Graded Targets

## Goal

Move beyond route/procedure/verification SFT examples into richer coding-agent
skills, and start producing the labels that on-policy distillation (M6) and
reward modeling (M7) consume.

## Why It Matters

The first TraceOtter dataset teaches flow-level behavior. To get closer to a
useful coding assistant, the model needs more detailed supervision for tool
selection, failure recovery, patch planning, and review behavior.

Two research-driven additions (see [RESEARCH-2026.md](RESEARCH-2026.md)):

- **Skill consolidation should stop being keyword heuristics.** Current
  `consolidate_skills` matches on `worktree` / `verification` / `dirty-tree`. The
  trace-derived-skills literature (Memp arXiv:2508.06433, CODESKILL
  arXiv:2605.25430, CodeMem arXiv:2512.20278) shows skills should be
  LLM-extracted, ideally executable, and carry confidence + update/decay rules.
- **Targets should be teacher-gradable.** Each target type should be expressible
  as a prompt the student answers and a teacher can score per token, so M5 output
  feeds M6 directly instead of being SFT-only.

## Target Types

| Target | Description |
| --- | --- |
| Route choice | Pick docs, review, direct edit, worktree, orchestration, or ask-for-context. |
| Tool choice | Pick search/read/edit/test commands from context. |
| Verification plan | Select focused tests and smoke checks. |
| Failure recovery | Respond to failed commands, missing files, and flaky tests. |
| Review critique | Identify bugs, regressions, and missing tests. |

## Proposed CLI

```bash
traceotter --json export-targets \
  --episodes .traceotter/local/episodes.jsonl \
  --targets route,tool,verification,recovery,review \
  --out .traceotter/targets
```

## Output Files

```text
.traceotter/targets/
  route_sft.json
  tool_sft.json
  verification_sft.json
  recovery_sft.json
  review_sft.json
  dataset_info.json
```

Use a single target file when training or evaluating one narrow behavior, such
as route selection or verification planning. Use the mixed export directory when
the student should learn the broader coding-agent loop across route, tool,
verification, recovery, and review decisions. Failed or non-imitable traces are
reserved for recovery/negative examples and are not emitted into imitation target
files.

## Acceptance Criteria

- Exported target types are independently testable.
- Each example includes provenance and quality labels.
- Failed traces are used as negative/recovery examples, not imitation examples.
- Training docs explain when to use single-target versus mixed-target SFT.

## Non-Goals

- No autonomous patch execution.
- No reward modeling in this milestone.
