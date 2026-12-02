# TraceOtter

TraceOtter is an OSS-oriented training pipeline for turning local coding-agent
trajectories into small-model training data.

It is built for this target loop:

```text
Codex JSONL + Claude JSONL + mini-ork runs
  -> ADP-inspired normalized episodes
  -> MemP-style procedural skill consolidation
  -> LLaMA-Factory SFT dataset/config
  -> on-policy distillation (student samples, teacher grades)
  -> later reward model + agentic RL (GRPO via verl)
```

## Why It Exists

No existing open-source project currently does the whole job automatically:

- normalize local Codex/Claude/mini-ork transcripts;
- consolidate recurring behavior into procedural memory;
- export small-model training data;
- gate replacement with replay/eval.

TraceOtter is the missing glue. It uses:

- **Agent Data Protocol (ADP)** as the normalization reference and conformance
  target (now a released schema + ~1.3M-trajectory dataset);
- **MemP** and the trace-derived-skills line (CODESKILL, CodeMem) as the
  procedural-memory consolidation references;
- **ADP** and **Open-SWE-Traces** (~207K trajectories) as public bootstrap data
  sources for later training mixes;
- **LLaMA-Factory** as the first SFT/QLoRA training target;
- **On-policy distillation** (via TRL) as the dense-reward, on-policy bridge
  between SFT and RL;
- **Agentic RL** (GRPO via verl) only after the evaluator/reward model is stable.

The research grounding for these choices is in
[../docs/roadmap/RESEARCH-2026.md](roadmap/RESEARCH-2026.md).

## CLI

```bash
traceotter --json doctor
```

Engineer-friendly distillation from generic JSONL history:

```bash
traceotter --json distill \
  --jsonl /path/to/jsonl/history \
  --out .traceotter/local \
  --limit-files 500
```

Normalize local traces:

mini-ork runs come from mini-ork's own export, which labels each run from its
verifier evidence. Write it first with `mini-ork traceotter export --out <file>`
(in the mini-ork repo). The old `--mini-ork <runs dir>` scraper is deprecated: its
episodes are never imitated and the manifest warns when it runs.

```bash
traceotter --json ingest \
  --codex $HOME/.codex/sessions \
  --claude $HOME/.claude/projects \
  --mini-ork-export .traceotter/mini-ork-episodes.jsonl \
  --out .traceotter/local \
  --limit-files 200
```

Consolidate procedural skills:

```bash
traceotter --json consolidate \
  --episodes .traceotter/local/episodes.jsonl \
  --out .traceotter/local/skills.json
```

Export LLaMA-Factory artifacts:

```bash
traceotter --json export-llamafactory \
  --episodes .traceotter/local/episodes.jsonl \
  --skills .traceotter/local/skills.json \
  --out .traceotter/local/llamafactory
```

Run the full local preparation pipeline:

```bash
traceotter --json pipeline \
  --codex $HOME/.codex/sessions \
  --claude $HOME/.claude/projects \
  --mini-ork-export .traceotter/mini-ork-episodes.jsonl \
  --out .traceotter/local \
  --limit-files 500
```

## Outputs

```text
.traceotter/local/
  manifest.json
  episodes.jsonl
  skills.json
  report.json
  llamafactory/
    traceotter_sft.json
    dataset_info.json
    llamafactory_sft.yaml
```

The LLaMA-Factory dataset uses an Alpaca-style shape:

```json
{
  "instruction": "Given this coding-agent task, choose the route, key procedure, and verification plan.",
  "input": "...episode context...",
  "output": "...route/procedure/verification..."
}
```

## Training

Copy or symlink the generated `dataset_info.json` and dataset JSON into your
LLaMA-Factory `data/` directory, then run the generated config:

```bash
llamafactory-cli train .traceotter/local/llamafactory/llamafactory_sft.yaml
```

Default base model:

```text
Qwen/Qwen3-4B-Instruct-2507
```

This keeps the project on the Qwen3 training/template path while remaining
small enough for early local or modest GPU experiments. Increase model size only
after the replay evaluator shows the dataset is clean.

Next larger target:

```text
Qwen/Qwen3-Coder-30B-A3B-Instruct
```

See `docs/MODELS.md` for the full model-selection rule.

## Public Bootstrap Data

TraceOtter's first local implementation does not download public datasets
automatically. The intended next dataset mixer (roadmap M4) should combine:

- local `episodes.jsonl`;
- the Agent Data Protocol (ADP) dataset (~1.3M unified trajectories);
- Open-SWE-Traces (~207K agentic trajectories, nine languages).

The local data should receive higher sampling weight for researcher-specific
behavior, while public SWE data should improve general coding-agent priors.
Conform episodes to the ADP schema (roadmap M2) so the mix is portable.

## Safety

TraceOtter redacts obvious token/API-key patterns, but this is not enough for
public release of private traces. Treat all generated datasets as private until
reviewed.

Do not train directly on raw transcripts. Train on normalized, redacted,
deduplicated, and labeled episodes.
