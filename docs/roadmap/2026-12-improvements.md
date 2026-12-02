# TraceOtter improvements — 2026-12 review

A code review of TraceOtter alongside the new mini-ork integration (`mini-ork.episodes/v1`).
Line numbers are as of `5f5416f`.

## Done

| Item | Commit |
|---|---|
| Ignore every `.mcp.json*` file. `.mcp.json.bak` held plaintext credentials, and the local cascade scripts ran `git add -A`; they now stage project paths only (local, gitignored change) | `7fd46c8` |
| One verification classifier, `is_verification_command`, for Codex and Claude. It replaced three that disagreed and kept the narrowed intent of the uncommitted `_VERIFY_CMD_RE` WIP | `99ef080` |
| "0 failed" / "Found 0 errors" no longer read as failures | `99ef080` |
| A run whose own tests failed is never `should_imitate` | `99ef080` |
| The two red tests in `test_grounded_labels.py`: the fixture now emits a real Bash `tool_use` | `99ef080` |
| Redaction ports mini-ork's rule set (AWS, private keys, gho_/ghs_/github_pat_, Slack, JWT, DSN credentials) and covers every episode field (command, files, cwd, sourcePath, testsRun), applied once in `parse_file` | `be8c804` |
| A bare home or volume dir (`"HOME": "/Users/x"`) is rewritten at any delimiter | `5f5416f` |
| Reloading `episodes.jsonl` keeps cost, tokens, tool counts, files and grounding (`Episode.from_dict`) | `0a4761f` |
| mini-ork runs come from the `mini-ork.episodes/v1` export (`--mini-ork-export`). Labels come from mini-ork's verifier evidence, and episode IDs hash the run id | `2288691` |
| Discovery skips copied repos (`*-work/`), `node_modules`, `.git`, `.venv`, `__pycache__` | `2288691` |

## Open — data quality (P1)

1. **Codex format drift** — `adapters.py` `_file_ops`, `_codex_tests_passed`, `_parse_codex_jsonl`.
   - Current Codex sessions call tools as `custom_tool_call` named `exec`, with list-shaped
     outputs and no `exited with code N`.
   - A 2026-11-26 session parses to 244 steps with 0 commands, 0 files written and
     `testsPassed: None`.
   - Payloads without text are dropped, so function calls never become steps.
2. **The goal is the injected preamble** — `_parse_claude_jsonl` / `_parse_codex_jsonl` take
   the first user message, which is often `<local-command-caveat>`, an `AGENTS.md` dump or a
   recipe prompt. Skip known preambles and take the first real task message.
3. **One price for every model** — `_PRICE_PER_MTOK` applies Sonnet prices to all models.
   Prefer a cost the trace reports (`result.total_cost_usd`, mini-ork's `llm_calls`), and use a
   per-model table only as a fallback.
4. **`--max-events-per-file` keeps the head** — `load_jsonl` drops the end of a session, so the
   final step and the late usage blocks are lost, and episodes lean towards `partial`. Keep the
   head and the tail instead.
5. **`--limit-files` starves later sources** — `pipeline.ingest` slices one sorted list, so a
   large Claude history means Codex and mini-ork files are never read. Apply the limit per root.
6. **The legacy `--mini-ork <runs dir>` scraper** — `_parse_mini_ork_artifact` still makes
   keyword-labelled one-step episodes. Now that the export exists, deprecate it, with a warning
   in the manifest when it runs.
7. **Path-based episode IDs for Claude and Codex** — `_episode_id` hashes the unresolved path,
   so `/Users/x/ps/...` and `/Volumes/.../ps/...` give different IDs for the same file. Resolve
   the path first, or hash the session id when there is one.
8. **The SFT gate drops most verified mini-ork runs** — `exporters._should_export_for_sft`.
   - The first full mini-ork export (577 runs, secure tier) produced 341 `shouldImitate`
     episodes but only 87 SFT examples.
   - The gate's task-type and quality filters were written for transcript-derived labels.
   - A `mini_ork_run` episode's label is already verifier-backed, so decide per source what the
     gate should still require.
9. **No skills from mini-ork episodes** — `skills.consolidate_skills` mines
   `labels.usefulSkillCandidates`, which `mini_ork_export.episode_from_record` leaves empty, so the
   same run mined 0 skills. Derive candidates from the run's verified step sequence, or from the
   recipe and node types.

## Open — robustness (P2)

10. `llm.py` `_run_teacher`:
   - `--teacher "claude -p"` fails, because the whole string is used as one executable;
   - the prompt goes in argv, so it can exceed size limits.
   Split the command with `shlex` and pass the prompt on stdin.
11. `llm.py` caching stores an error or a rejected output as the draft, so one transient failure
   pins that target for good. Cache only accepted output.
12. Default output dirs are relative to the current directory (`llm.py`, `train.py`,
    `onpolicy.py`, and the export config's `output_dir`), so outputs land wherever the caller
    happens to be.
13. `eval.py` appends to the regression history on every run, so it is not idempotent, and
    `train.py` crashes when `git` is missing.
14. Skills are n-gram titles ("edit+edit") with three template procedures, and the pipeline
    (`min_support=2`) and CLI (`1`) defaults disagree.
15. Packaging: no extras for `trl` / `verl` / `llamafactory`, which `onpolicy.py`, `reward.py`
    and `train.py` target, and `traceotter.egg-info/SOURCES.txt` is stale.
16. Docs:
    - `docs/roadmap/README.md` marks M1–M8 planned, though they are implemented;
    - the untracked `CLAUDE.md` lists 6 of the 14 subcommands;
    - the roadmap's `eval` example omits the required `--predictions`.
17. `tests/test_traceotter.py:261` assigns an unused variable (lint F841).

## Integration with mini-ork

- **Data path (done):** mini-ork's `mini-ork traceotter analytics|skills|dataset` exports
  `mini-ork.episodes/v1` and runs this pipeline with `--mini-ork-export`, in this repo's
  directory. TraceOtter's location comes from `TRACEOTTER_HOME` or `traceotter_home` in
  `<MINI_ORK_HOME>/config/traceotter.yaml`, where `export.tier: secure` also limits the export
  to allowlisted repos. The record schema is documented in mini-ork's `docs/TRACEOTTER.md`.
- **Next, the other direction:** serve the trained route model
  (`saves/rp-researcher-qwen3-4b`, route accuracy 0.72 vs 0.0 base, n=150) behind a local
  OpenAI-compatible server. Register it in mini-ork as a shadow routing policy that records its
  prediction next to the real route, so it is measured before it decides anything.
