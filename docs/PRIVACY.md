# TraceOtter Privacy Guide

TraceOtter is designed for local processing of coding-agent histories. The OSS
development path uses only sanitized synthetic fixtures so contributors can run
tests and examples without private data.

## Data Intentionally Absent

The repository must not contain:

- raw Codex, Claude, or mini-ork session histories;
- customer prompts, proprietary source code, or incident logs;
- real repository paths from private machines;
- API keys, tokens, cookies, credentials, or cloud resource names;
- generated training datasets derived from unreviewed private traces.

The files under `examples/fixtures/` are synthetic and exist only to exercise the
local parsers, quality gates, and exporters.

## Local-Only Quickstart

The contributor quickstart installs TraceOtter locally, runs the synthetic
fixture pipeline, and executes tests. It must not require telemetry, hosted
services, secret configuration, cloud credentials, or automatic upload.

Generated artifacts such as `episodes.jsonl`, `skills.json`, and
LLaMA-Factory datasets can still contain sensitive data when produced from real
local histories. Keep those outputs outside the repository unless they have been
manually reviewed and reduced to synthetic examples.

## Adding Examples

When adding an example, fixture, or regression case:

1. Start from fake names, fake paths, and fake timestamps.
2. Preserve only the structural behavior needed by the test.
3. Avoid realistic secrets or token-shaped strings.
4. Document the fixture's purpose and synthetic provenance.

If the safest reproduction still depends on private traces, do not commit it.
Describe the issue and add a new synthetic fixture that captures the public part
of the behavior instead.
