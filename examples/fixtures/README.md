# Synthetic Fixtures

This directory contains sanitized, synthetic TraceOtter inputs for local
quickstarts, tests, and documentation examples.

## Files

- `rollout-synthetic-oss.jsonl` is a fake Codex-style session. It includes a
  user request, evidence-gathering steps, a synthetic edit summary, a test
  command, and a final response.

## Provenance

All values are invented. The fixture does not contain real prompts, customer
data, private repository paths, tokens, credentials, or copied agent history.

Use it with:

```bash
python -m traceotter.cli --json distill \
  --jsonl examples/fixtures \
  --out /tmp/traceotter-fixture-demo \
  --limit-files 20
```
