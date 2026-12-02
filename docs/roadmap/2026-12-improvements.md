# TraceOtter improvements — 2026-12 review

A code review of TraceOtter alongside the new mini-ork integration (`mini-ork.episodes/v1`).
Line numbers are as of `5f5416f`. Updated 2026-12-02 after the P1/P2 fixes.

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
| Codex format drift: `item_completed` items (CommandExecution, UserMessage, AgentMessage) become steps with real exit codes, written files and commits; failure modes come from exit codes and errored results, not words in prose; status reflects how a session ended (P1 #1) | `5456448` |
| The goal skips injected preambles (`<local-command-caveat>`, `AGENTS.md` dumps) (P1 #2) | `6a5dc1c` |
| Cost: a cost the trace reports wins; otherwise a per-model price table (P1 #3) | `2523a73` |
| `--max-events-per-file` keeps the head and the tail; `--limit-files` applies per root (P1 #4, #5) | `df782c7` |
| The `--mini-ork <runs dir>` scraper is deprecated: never imitated, counted and warned about in the manifest (P1 #6) | `f79ea43` |
| Episode ids hash the session id + file name, else the resolved path (P1 #7) | `44d4d77` |
| mini-ork nodes without transcripts become steps; the SFT gate lets mini-ork's label decide; skills mined from export episodes. Full export: SFT 430 of 434 verified runs (was 172), skills 66 (was 0) (P1 #8, #9) | `253ca5a`, `5e1ed30` |
| `grep 'pytest'`, `echo "make lint"` and `git log -- tests/` are no longer test steps | `25456ef` |
| Teacher command split with `shlex`, prompt on stdin; only accepted output is cached (P2 #10, #11) | `6777446` |
| llm cache and onpolicy output default to `$TRACEOTTER_STATE_DIR` / `~/.traceotter`; train runs go to `<dataset>/runs`; eval history is idempotent; no git means no commit, not a crash (P2 #12 partly, #13) | `b00608c` |
| No chat or same-kind n-gram skills; procedures come from the supporting episodes; `--min-support` defaults to 2 everywhere (P2 #14) | `5e1ed30` |
| `[llamafactory]`, `[trl]`, `[verl]` extras (P2 #15) | `03165a3` |
| Roadmap status and the eval example; the untracked `CLAUDE.md` refreshed locally (P2 #16) | `07ff135` |
| ruff F841 (P2 #17) | `98d14d7` |

## Open

1. **The export config's `output_dir` is still relative** (`saves/traceotter-qwen3-4b-lora` in
   `exporters._llamafactory_config`), so LLaMA-Factory writes the adapter wherever it is launched.
   Anchoring it to the dataset dir changes three existing test assertions that pin the literal;
   that needs a decision before it changes.
2. **mini-ork work can be counted twice.** mini-ork's Claude lanes also leave session files
   under `~/.claude/projects`, so ingesting that root next to the export adds each node's work
   again as a `claude_jsonl` episode. Skip Claude sessions whose cwd is a mini-ork run or
   worktree dir when an export is also ingested, or match on session ids if the export
   carries them.
3. **Probe recipes appear as route skills** (`recipe:code-fix__probe_19631_0`). These are real
   records of mini-ork's probe runs; decide on the mini-ork side whether the export should
   mark or omit probe runs.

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
