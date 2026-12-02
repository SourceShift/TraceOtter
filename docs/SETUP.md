# TraceOtter Setup

## 1. Create the Environment

```bash
cd ~/ps/TraceOtter
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

## 2. Check the CLI

```bash
traceotter --json doctor
```

Expected shape:

```json
{"adapters":["codex_jsonl","claude_jsonl","mini_ork_run"],"ok":true,"package":"traceotter","trainerExport":"llamafactory"}
```

## 3. Build a Local Dataset

mini-ork runs come from mini-ork's own export, which labels each run from its
verifier evidence. Write it first with `mini-ork traceotter export --out <file>`
(in the mini-ork repo). The old `--mini-ork <runs dir>` scraper is deprecated: its
episodes are never imitated and the manifest warns when it runs.

```bash
traceotter --json pipeline \
  --codex $HOME/.codex/sessions \
  --claude $HOME/.claude/projects \
  --mini-ork-export .traceotter/mini-ork-episodes.jsonl \
  --out .traceotter/local \
  --limit-files 500
```

## 4. Inspect Before Training

```bash
head -n 3 .traceotter/local/episodes.jsonl
head -n 20 .traceotter/local/llamafactory/traceotter_sft.json
cat .traceotter/local/report.json
```

Review the dataset for private content before copying it to any shared machine.

## 5. Train

Install LLaMA-Factory separately, then run:

```bash
llamafactory-cli train .traceotter/local/llamafactory/llamafactory_sft.yaml
```

Do not add agentic RL (GRPO via verl) until the replay evaluator and reward model
can reject bad patches, unsafe shell actions, and unverified completions.
On-policy distillation (roadmap M6) is the cheaper step to reach for first.

