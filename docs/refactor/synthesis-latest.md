# Bug audit (synthesis) — report only, no fixes

## Summary
- Total unique bugs: 19
- By severity: P0 1 · P1 8 · P2 8 · P3 2
- By consensus: 2/2 8 · 1/2 11
- Coverage: Bugs were found in LLaMA-Factory SFT export, dataset quality gates, eval CLI/eval reporting, richer distillation targets, OPD export, reward/verl export, public bootstrap mixing, training wrapper, input/transcript ingest, and the generated audit target. No lens reported a confirmed zero-bug feature; see coverage gap report.

## P0 — Critical bugs
- [BUG-001] [CONSENSUS: 2/2] [DISPUTED-SEVERITY: P0 (minimax) vs P1 (kimi)] Completed-but-rejected traces are exported as positive SFT examples
  - File: `traceotter/exporters.py:43`
  - Feature: LLaMA-Factory SFT export
  - Symptom: A trace explicitly labeled `shouldImitate: false` can still appear in `traceotter_sft.json` when its outcome status is `completed`.
  - Root cause: `_should_export_for_sft` exports an episode when either `should_imitate` is true or `outcome.status == "completed"`.
  - Reproduction: Run `export-llamafactory`, `pipeline`, or `mix` on an episode with `labels.shouldImitate=false` and `outcome.status=completed`; the generated dataset contains the episode text in `traceotter_sft.json`.
  - Impact: The user may train a model on behavior they explicitly marked unsafe or undesirable.
  - Fix shape: Require `episode.labels.should_imitate` for positive SFT exports, with a separate explicit path for non-imitation examples.

## P1 — Visible breakage
- [BUG-002] [CONSENSUS: 2/2] Private absolute paths are warned about but still flow into exported datasets
  - File: `traceotter/quality.py:120`
  - Feature: Dataset quality gates
  - Symptom: Quality reports show `private_path` warnings, but `filtered_episodes.jsonl` still includes those episodes and downstream exports can contain `/Users/...`, `/home/...`, `/Volumes/...`, or Windows user paths.
  - Root cause: `_episode_warnings` emits `private_path` with `exclude=False`, and `EXCLUDED_TYPES` does not include `private_path`.
  - Reproduction: Run `traceotter quality` on an episode containing `/Users/alice/project`; `warnings.jsonl` has `type=private_path`, but `filtered_episodes.jsonl` still includes that episode.
  - Impact: Private local context can enter generated training datasets despite the quality-gate contract.
  - Fix shape: Make `private_path` an excluding warning or redact path fields before writing filtered episodes.

- [BUG-003] [CONSENSUS: 2/2] OPD export is not quality-gated and includes raw private context
  - File: `traceotter/onpolicy.py:27`
  - Feature: On-policy distillation export
  - Symptom: OPD prompts can include raw `cwd` values and can be built from failed, unsafe, private-path, secret-containing, or non-imitable episodes.
  - Root cause: `export_onpolicy` builds prompts from every episode with a non-empty `user_goal` and does not enforce the M2 quality gate.
  - Reproduction: Run `traceotter --json distill-onpolicy --episodes .traceotter/local/episodes.jsonl ...` on raw episodes that would fail `traceotter quality`; those prompts are still written and counted in `metadata.json`.
  - Impact: The OPD workflow bypasses the quality gate required by the milestone docs and can export unsafe/private prompt data.
  - Fix shape: Accept only prefiltered episodes or run/enforce quality gates before prompt export.

- [BUG-004] [CONSENSUS: 2/2] [DISPUTED-SEVERITY: P1 (minimax) vs P2 (kimi)] Target export teaches route labels that eval rejects
  - File: `traceotter/targets.py:159`
  - Feature: Richer distillation route targets
  - Symptom: `export-targets` can emit `expectedLabel: review` or `expectedLabel: docs`, while `traceotter eval` rejects those as invalid route predictions.
  - Root cause: `_route_label` can emit labels outside the evaluator's accepted route set and outside the declared route taxonomy.
  - Reproduction: Train or prompt a model from `route_sft.json`, then evaluate a route output such as `review` or `docs` with `traceotter eval`.
  - Impact: The training target and evaluator disagree, making a model look broken for following TraceOtter's own exported labels.
  - Fix shape: Define one canonical route enum and reuse it across target export, eval, and docs.

- [BUG-005] [CONSENSUS: 2/2] [DISPUTED-SEVERITY: P1 (minimax) vs P2 (kimi)] Reward export treats unverified completed traces as positive examples
  - File: `traceotter/reward.py:228`
  - Feature: Reward-model export
  - Symptom: A completed trace with `testsPassed: null` and no verification commands can be listed under `positiveEpisodeIds` and become positive reward data.
  - Root cause: `_positive_imitable` accepts any `should_imitate` completed episode where `tests_passed is not False`, including unknown test status.
  - Reproduction: Run `traceotter export-reward` on an episode with `status=completed`, `shouldImitate=true`, `testsPassed=null`, and no `testsRun`; `reward_report.json.positiveEpisodeIds` includes it.
  - Impact: Reward data can treat unverified traces as preferred examples despite the milestone's verification-gated RL contract.
  - Fix shape: Require explicit verification evidence for positive reward examples.

- [BUG-006] [CONSENSUS: 2/2] [DISPUTED-SEVERITY: P1 (minimax) vs P2 (kimi)] Eval violates JSON mode on validation errors
  - File: `traceotter/cli.py:148`
  - Feature: Evaluation CLI
  - Symptom: With `--json`, invalid predictions or missing files can produce a Python traceback instead of a stable `{ "ok": false, ... }` response.
  - Root cause: The `eval` branch does not catch `ValueError` or `FileNotFoundError` from `_episodes_from_jsonl` or `run_eval`, unlike adjacent subcommands.
  - Reproduction: Run `python -m traceotter.cli --json eval --episodes missing.jsonl --predictions missing.jsonl --out /tmp/eval`, or evaluate a predictions file with an invalid route label.
  - Impact: One bad prediction row or missing input aborts the entire evaluation and breaks automation expecting JSON output.
  - Fix shape: Wrap the eval branch in the same error-to-JSON pattern used by adjacent subcommands.

- [BUG-007] [CONSENSUS: 1/2] Missing input roots produce a successful empty training export
  - File: `traceotter/adapters.py:17`
  - Feature: `traceotter distill` / `traceotter pipeline`
  - Symptom: A mistyped `--jsonl`, `--codex`, `--claude`, or `--mini-ork` path exits successfully with `ok: True`, `episodes: 0`, and an empty LLaMA-Factory dataset.
  - Root cause: Missing input roots are treated as empty inputs instead of invalid user-supplied paths.
  - Reproduction: Run `traceotter --json distill --jsonl /wrong/path --out .traceotter/local`.
  - Impact: Generated artifacts look legitimate until downstream training quality is empty.
  - Fix shape: Validate explicitly supplied roots before ingest and fail JSON mode with a structured error.

- [BUG-008] [CONSENSUS: 1/2] Malformed transcript lines are silently dropped during ingest
  - File: `traceotter/adapters.py:34`
  - Feature: JSONL history ingest
  - Symptom: Sessions with malformed JSONL lines disappear from `episodes.jsonl` with no warning count, skipped-file reason, or line number.
  - Root cause: Invalid JSONL lines are skipped without surfacing ingest diagnostics.
  - Reproduction: Ingest a Codex/Claude JSONL file that contains one invalid line among otherwise useful history.
  - Impact: Useful session data can be lost with no artifact telling the user which source line was discarded.
  - Fix shape: Record skipped-line diagnostics with source path and line number during ingest.

- [BUG-009] [CONSENSUS: 1/2] Failed LLaMA-Factory execution escapes the JSON CLI contract
  - File: `traceotter/train.py:37`
  - Feature: Training wrapper
  - Symptom: If `llamafactory-cli train ...` exits non-zero, `traceotter --json train` raises a subprocess traceback instead of returning `ok: false`.
  - Root cause: The training subprocess failure path is not converted into the stable JSON error contract.
  - Reproduction: Run `traceotter --json train --dataset ...` with an installed but failing `llamafactory-cli`.
  - Impact: Automation loses the failing command and status in the moment when a structured training error is most needed.
  - Fix shape: Catch `CalledProcessError` in the train command path and emit the existing JSON error envelope.

## P2 — Degraded behaviour
- [BUG-010] [CONSENSUS: 2/2] Fractional local weights are rounded up in export but reported as fractional
  - File: `traceotter/mix.py:176`
  - Feature: Public bootstrap mixer
  - Symptom: `--local-weight 1.1` reports `weightedSourceCounts` as `1.1` per local row but actually exports two copies.
  - Root cause: `weighted_export_episodes` computes `local_copies = ceil(local_weight)` and duplicates every local episode that many times.
  - Reproduction: Run `traceotter mix --local-weight 1.1`; compare `weightedSourceCounts.local == 1.1` with `exportSourceCounts.local == 2`.
  - Impact: The report and generated dataset disagree, so the user cannot reason about the real training distribution.
  - Fix shape: Implement deterministic weighted sampling or require/document integer replication weights.

- [BUG-011] [CONSENSUS: 2/2] Re-running train within the same second can crash on run metadata creation
  - File: `traceotter/train.py:138`
  - Feature: LLaMA-Factory training wrapper
  - Symptom: A quick repeated `traceotter train --dry-run` can fail with `FileExistsError` instead of returning JSON.
  - Root cause: `_write_run_metadata` uses a seconds-resolution timestamp and `mkdir(..., exist_ok=False)`.
  - Reproduction: Invoke `traceotter train --dry-run` twice rapidly with the same `cwd`; the second invocation can fail before printing a JSON payload.
  - Impact: Valid reruns can fail due to metadata path collisions.
  - Fix shape: Include a monotonic suffix or use collision-safe run metadata naming.

- [BUG-012] [CONSENSUS: 1/2] Overlong gate ignores commands, artifacts, outcome text, and labels
  - File: `traceotter/quality.py:213`
  - Feature: Dataset quality gates
  - Symptom: Large commands, file lists, artifacts, residual-risk text, or other serialized fields can exceed the training cutoff while the quality gate reports the episode as acceptable.
  - Root cause: `_episode_size` counts only `userGoal` and step `summary` strings.
  - Reproduction: Put a 40k-character command or artifact content into an otherwise short episode; `report.json.warningCounts` will not include `overlong`.
  - Impact: Exported examples can exceed training cutoffs despite passing quality checks.
  - Fix shape: Measure the serialized training/example payload or full episode JSON size.

- [BUG-013] [CONSENSUS: 1/2] Tool-choice target can output a generic `tool` label instead of a concrete tool family
  - File: `traceotter/targets.py:109`
  - Feature: Richer tool targets
  - Symptom: `tool_sft.json[*].expectedLabel` can be `tool`, which is not one of the concrete command families the contract says to teach.
  - Root cause: `_expected("tool")` accepts `_last_action_kind(..., {"search", "read", "edit", "test", "tool"})`.
  - Reproduction: Export targets for an episode whose last command-bearing step has `action_kind="tool"`; `tool_sft.json[*].expectedLabel` is `tool`.
  - Impact: The student may be trained to answer a generic label instead of a usable tool family.
  - Fix shape: Infer a concrete family from command text or exclude generic `tool` from valid labels.

- [BUG-014] [CONSENSUS: 1/2] `verl` dataset rows do not satisfy the config's response-key contract
  - File: `traceotter/reward.py:188`
  - Feature: Reward export / verl prep
  - Symptom: `train_config.yaml` declares `response_keys: chosen,rejected`, but `dataset.jsonl` includes `process` and `verifiable` rows with only `prompt`, `reward`, and `provenance`.
  - Root cause: `_write_verl_artifacts` appends heterogeneous row schemas under a config that expects uniform preference response keys.
  - Reproduction: Run `traceotter export-reward --verl ...` and inspect `dataset.jsonl`; rows with `source=process` or `source=verifiable` lack `chosen` and `rejected`.
  - Impact: A trainer reading the config cannot parse most rows uniformly.
  - Fix shape: Split preference/process/verifiable datasets or make the verl config match each row schema.

- [BUG-015] [CONSENSUS: 1/2] Reward export reports success even when it creates no preference pairs
  - File: `traceotter/reward.py:39`
  - Feature: Reward-model export
  - Symptom: `export-reward` returns `ok: True` and writes `reward_report.json` even if `preferences.jsonl` is empty.
  - Root cause: Zero preference pairs are not treated as an invalid or degraded reward export outcome.
  - Reproduction: Export reward data from all-positive episodes, all-negative episodes, or episodes whose quality ordering prevents pair creation.
  - Impact: The primary reward artifact cannot train preference ranking, but the success status hides that failure.
  - Fix shape: Surface zero preference pairs as a structured warning or failure in the reward report/CLI status.

- [BUG-016] [CONSENSUS: 1/2] Public dataset JSON parse errors abort the entire mix
  - File: `traceotter/mix.py:90`
  - Feature: Public bootstrap mixer
  - Symptom: A single malformed `.json` or `.jsonl` public file stops `traceotter mix` before it writes a skipped-record report.
  - Root cause: File-level parse failures bypass the existing `recordsSkipped` reporting path.
  - Reproduction: Run `traceotter mix --adp /data/adp --open-swe /data/open-swe-traces ...` against a directory containing one corrupt JSON file.
  - Impact: One corrupt public dataset file prevents partial usable output and hides which file failed in a report artifact.
  - Fix shape: Catch public-file parse errors and record them in the mixer report.

- [BUG-017] [CONSENSUS: 1/2] Reader-shell ask composer target is absent from this repo
  - File: `kickoffs/auto/audit-generated.md:8`
  - Feature: Reader-shell "Ask about this book" chat composer
  - Symptom: The audit target names `ReaderShellComposer.tsx`, `ReaderShellAskRail.tsx`, `useChatSessions.ts`, `ChatThreadBody.tsx`, and `/api/chat-sessions/:id/stream`, but this checkout exposes only the TraceOtter CLI package.
  - Root cause: The workflow dispatch points the lens at a frontend/backend feature that is not present in `/Volumes/docker-ssd/ps/TraceOtter`.
  - Reproduction: Try to validate the reader-shell ask rail behavior in this run's target checkout; `rg` finds no reader-shell files or chat-session backend.
  - Impact: The audit target cannot be exercised or fixed in this repository.
  - Fix shape: Point the generated audit kickoff at the repository that actually contains the reader-shell feature.

## P3 — Sharp edges / footguns
- [BUG-018] [CONSENSUS: 1/2] OPD metadata is not recorded under `.traceotter/runs/`
  - File: `traceotter/onpolicy.py:34`
  - Feature: On-policy distillation export
  - Symptom: OPD metadata is written only to the selected output directory as `metadata.json`.
  - Root cause: The OPD export path does not create the run ledger path promised for repeatable weekly loops.
  - Reproduction: Run `traceotter distill-onpolicy --out /tmp/opd`; `/tmp/opd/metadata.json` exists, but no `.traceotter/runs/<run>/metadata.json` is created.
  - Impact: Weekly OPD runs are harder to discover and compare from the documented run ledger.
  - Fix shape: Mirror M3 run metadata under `.traceotter/runs/` or update the contract to the output-dir-only design.

- [BUG-019] [CONSENSUS: 1/2] Evaluation report omits the rubric score promised by M1
  - File: `traceotter/eval.py:273`
  - Feature: Evaluation harness
  - Symptom: The markdown report prints route accuracy, verification coverage, failed-trace rejection, process score, and safety warnings, but no aggregate rubric score.
  - Root cause: Per-case `rubric.score` exists, but no aggregate rubric score is included in `metrics` or `report.md`.
  - Reproduction: Run `traceotter eval` and inspect `report.json.metrics` or `report.md`; there is no `rubricScore` or rubric aggregate.
  - Impact: The report misses one of the process/rubric scores promised by the M1 evaluation harness contract.
  - Fix shape: Aggregate `case["rubric"]["score"]` into metrics and render it in JSON and markdown reports.

## Disputed entries
- BUG-001 `traceotter/exporters.py:43` — MiniMax rated P0 because rejected behavior becomes a hidden imitation target; Kimi rated P1 because it violates the `shouldImitate` export gate.
- BUG-004 `traceotter/targets.py:159` — MiniMax rated P1 because exported route labels are later rejected by eval; Kimi rated P2 because the labels diverge from the documented taxonomy.
- BUG-005 `traceotter/reward.py:228` — MiniMax rated P1 because unverified traces become positive reward data; Kimi rated P2 because the reward milestone's verification gate is bypassed.
- BUG-006 `traceotter/cli.py:148` — MiniMax rated P1 for invalid-route crashes in JSON eval; Kimi rated P2 for uncaught eval errors such as missing files.

## Coverage gap report
- Features with zero bugs found: none identifiable from the two lens reports.
- Scope gap: The generated audit target references reader-shell frontend/backend files that are absent from this TraceOtter checkout, so reader-shell chat composer coverage is not meaningful in this run.
- Follow-up flag: The lenses focused on CLI/data-contract surfaces with concrete findings; absence of findings for any other feature may mean the panel did not inspect it, not that it is well-tested.
