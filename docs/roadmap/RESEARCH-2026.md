# Research Alignment (2025-2026)

This brief grounds the TraceOtter roadmap in current research. It was compiled
from a web sweep (Perplexity) and the libwit arXiv corpus (~168K AI/ML/CS
papers) in June 2026. It exists so the roadmap is not just internally tidy but
also pointed at where the field is actually moving.

The one-line takeaway: **plain off-policy SFT is no longer the frontier for
training small coding agents. The field has moved to on-policy distillation and
verifiable/process rewards, and TraceOtter already owns the hardest input that
both need — real teacher trajectories.**

## The Training-Method Shift

The dominant 2025-2026 question is no longer "how do we collect SFT data" but
"how do we supervise a small model on its *own* mistakes, densely, without the
cost of full RL."

| Method | Sampling | Reward density | Where TraceOtter is |
| --- | --- | --- | --- |
| Supervised fine-tuning (SFT) | off-policy | dense (per token) | M0 today |
| Reinforcement learning (RLVR/GRPO) | on-policy | sparse (per episode) | M7, gated |
| On-policy distillation (OPD) | on-policy | dense (per token) | **missing — new M6** |

```mermaid
flowchart LR
    SFT["Off-policy SFT<br/>(M0 today)<br/>cheap, exposure bias"]
    OPD["On-policy distillation<br/>(new M6)<br/>on-policy + dense reward"]
    RL["RLVR / GRPO<br/>(M7)<br/>on-policy, sparse, costly"]
    SFT -->|"student samples its own<br/>trajectories, teacher grades<br/>each token (reverse KL)"| OPD
    OPD -->|"only when a verifiable<br/>reward and eval gate exist"| RL
```

### Why this matters for TraceOtter

- **Off-policy SFT has exposure bias.** The student trains only in states the
  teacher visited. When the small model makes an early mistake the teacher never
  makes, it drifts into states it never saw in training and cannot recover. This
  is the compounding-error problem, and it is exactly what hurts small
  coding agents on long, multi-step tasks. (Thinking Machines, *On-Policy
  Distillation*, Oct 2025.)
- **On-policy distillation fixes the bias while staying cheap.** The student
  generates its own trajectories; a frozen teacher scores each token via reverse
  KL. The Qwen3 Technical Report (Table 21) reports OPD reaching higher reasoning
  scores than RL at roughly **1/10 the compute** (74.4% vs 67.6% AIME'24; 1,800
  vs 17,920 GPU-hours). Thinking Machines replicated this and measured a
  **50-100x** efficiency gain over RL when distilling a fixed teacher policy.
- **OPD is the right tool for continual learning.** TraceOtter's "re-distill
  weekly" loop is continual learning. Plain SFT on fresh data causes
  catastrophic forgetting of instruction-following; OPD against an earlier
  checkpoint restores behavior without losing new knowledge. This makes OPD the
  natural engine for TraceOtter's repeat loop, not just a one-off training trick.

Representative work in the libwit corpus:

- `SOD: Step-wise On-policy Distillation for Small Language Model Agents`
  (arXiv:2605.07725) — OPD for tool-integrated reasoning in *small* models;
  dense token-level teacher supervision beats sparse GRPO outcome rewards.
- `On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn
  Agents` (arXiv:2606.15912).
- `SAGE-OPD: Selective Agent-Guided Intervention for Multi-Turn On-Policy
  Distillation` (arXiv:2606.19659) — addresses error compounding across turns.
- `A Survey of On-Policy Distillation for Large Language Models`
  (arXiv:2604.00626).
- `Structured Agent Distillation` (arXiv:2505.13820), `AgentDistill`
  (arXiv:2506.14728), `Distilling LLM Agent into Small Models with Retrieval and
  Code Tools` (arXiv:2505.17612).

## Verifiable and Process Rewards Replace Plain Preference Pairs

The roadmap's reward milestone was framed around better/worse preference pairs.
The 2026 reality for code is richer:

- **RLVR is the de facto post-training stage for code**, because code has a clean
  verifier (tests pass / fail). But its efficacy *drops in multi-step agentic
  settings* where the only signal is terminal success. (`Agent-RLVR`,
  arXiv:2506.11425.)
- **Binary terminal rewards under-supervise intermediate behavior.** The field is
  moving to **process / rubric / step-level rewards**: `Beyond Verifiable
  Rewards: Rubric-Based GRM for Reinforced Fine-Tuning SWE Agents`
  (arXiv:2604.16335), `SWE-RM: Execution-free Feedback for Software Engineering
  Agents` (arXiv:2512.21919), `Reward Engineering for RL in Software Tasks`
  (arXiv:2601.19100).
- **Verification is itself a trainable skill.** `ReVeal` (arXiv:2506.11442) widens
  the generation-verification loop so the agent learns to self-verify — which
  aligns with TraceOtter's verification-first labeling philosophy.

Implication: TraceOtter's `Outcome` (tests run, tests passed) and per-`Step`
`grounded_in_evidence` flags are already a process-reward substrate. The reward
milestone should produce process/rubric signals, not just A/B pairs.

## Trace-Derived Skills Are a Real Subfield Now

TraceOtter's `consolidate_skills` is currently keyword heuristics (worktree /
verification / dirty-tree). The literature has moved well past that:

- `Memp: Exploring Agent Procedural Memory` (arXiv:2508.06433) — TraceOtter's
  stated reference; distills trajectories into step-by-step procedures *and*
  higher-level scripts, with learnable update/recall.
- `CODESKILL: Learning Self-Evolving Skills for Coding Agents`
  (arXiv:2605.25430) — names TraceOtter's exact gap: "existing skill
  construction relies on fixed prompts and heuristic update rules."
- `Synthesizing Procedural Memory` / CodeMem (arXiv:2512.20278) — argues
  **executable code is the optimal representation** for procedural memory.
- `Socratic-SWE: Self-Evolving Coding Agents via Trace-Derived Agent Skills`
  (arXiv:2606.07412), `Trajectory-Informed Memory Generation` (arXiv:2603.10600),
  `Agentic Context Engineering (ACE)` (arXiv:2510.04618).

Implication: skill consolidation should become LLM-assisted, produce
verifiable/executable procedures, and carry confidence + decay + update rules
rather than static keyword matches.

## Public Data and Schema Standardization Are No Longer "Planned"

The datasets the roadmap listed as future sources now exist as concrete releases:

- **Agent Data Protocol (ADP)** — `Unifying Datasets for Diverse, Effective
  Fine-tuning of LLM Agents` (arXiv:2510.24702): a standard trajectory schema
  plus the largest public agent-training dataset (~1.3M trajectories). This is
  the normalization target TraceOtter cited; it is now a real spec to conform to.
- **Open-SWE-Traces** — ~207K agentic trajectories across nine languages
  (arXiv:2606.16038).
- **SWE-Gym** and successors (`SWE-Lego`, `SWE-Master`, `SWE-World`) — trajectory
  SFT for SWE agents with Docker-free, scalable environments.

Implication: TraceOtter's episode schema should be expressible as / convertible
to ADP so local traces can be mixed with these public corpora and so TraceOtter
output is portable to other trainers.

## Small Models Are the Point, Confirmed

NVIDIA's `Small Language Models are the Future of Agentic AI` (arXiv:2506.02153)
argues SLMs are sufficient, cheaper, and more suitable for the narrow, repeated
sub-tasks agents actually perform, and that the path is specialization via
fine-tuning and distillation. This is TraceOtter's thesis verbatim — the roadmap
should lean into it rather than treat small models as a temporary cost
compromise.

Model landscape note (June 2026): `Qwen3-Coder-Next` (Apache-2.0, built for
coding agents and local dev) is a strong new student/default candidate; larger
open models (GLM-5.2, Qwen3-Coder-480B, DeepSeek V4, Kimi K2.6, MiniMax M3) are
viable distillation teachers. See `docs/MODELS.md`.

## Tooling Reality Check (affects M3, M6, M7)

| Stage | Right tool (2026) | Notes |
| --- | --- | --- |
| SFT / DPO / KTO / reward modeling | LLaMA-Factory | Already TraceOtter's target; supports SFT, RM, PPO, DPO, KTO, ORPO. |
| On-policy distillation | TRL (dedicated distillation trainer) / Tinker cookbook | OPD is not a first-class LLaMA-Factory feature; TRL v1 ships on-policy distillation. |
| Agentic RL (GRPO/DAPO) | verl | Production RL: PPO, GRPO, DAPO, REINFORCE++, async agentic RL. Replaces the older Agent-R1 framing. |

## How This Reshapes the Roadmap

```mermaid
flowchart TD
    M0["M0 Distillation Bootstrap (done)"] --> M1["M1 Evaluation Harness<br/>+ rubric / process / trajectory eval"]
    M1 --> M2["M2 Dataset Quality Gates<br/>+ ADP schema conformance"]
    M2 --> M3["M3 Training Automation<br/>LLaMA-Factory SFT/DPO"]
    M3 --> M4["M4 Public Bootstrap Mixer<br/>ADP 1.3M + Open-SWE-Traces 207K"]
    M4 --> M5["M5 Richer + Teacher-Graded Targets<br/>tool / recovery / review"]
    M5 --> M6["M6 On-Policy Distillation (NEW)<br/>student samples, teacher grades, TRL"]
    M6 --> M7["M7 Reward Modeling & Agentic RL<br/>process/rubric/execution rewards, verl GRPO"]
    M1 -.gates.-> M6
    M1 -.gates.-> M7
    M7 --> M8["M8 OSS Readiness"]
    M6 -.feeds new traces.-> M1
```

The spine is unchanged: **evaluation and data quality come before bigger models
and RL.** The change is inserting on-policy distillation as the dense-reward,
on-policy bridge between SFT and RL (new M6), and modernizing the reward
milestone (M7) around process/verifiable rewards instead of preference pairs
alone.

## Sources

Primary anchors (high confidence, multiply corroborated):

- Thinking Machines Lab, *On-Policy Distillation*, Oct 2025 —
  https://thinkingmachines.ai/blog/on-policy-distillation
- Qwen3 Technical Report, Table 21 (OPD vs RL compute).
- ADP, arXiv:2510.24702 · Memp, arXiv:2508.06433 · Agent-RLVR, arXiv:2506.11425 ·
  ReVeal, arXiv:2506.11442 · NVIDIA SLM, arXiv:2506.02153 · ACE, arXiv:2510.04618.

Representative 2026 work (libwit corpus; cited inline above): SOD 2605.07725,
OPD-Curriculum 2606.15912, SAGE-OPD 2606.19659, OPD Survey 2604.00626, CODESKILL
2605.25430, Rubric-GRM 2604.16335, SWE-RM 2512.21919, Socratic-SWE 2606.07412.

> Note: arXiv IDs in the 26xx range are 2026 preprints retrieved from the libwit
> corpus. Treat individual IDs as representative pointers; the *trends* are what
> the roadmap commits to, and those are corroborated across multiple independent
> sources.
