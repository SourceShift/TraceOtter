# TraceOtter Implementation Review (2026): What We Got Wrong, and How to Fix It

A research-grounded critique of the current TraceOtter data pipeline, written
after running it end-to-end on real history (13,254 sessions → 5,631 researcher
episodes → 3,896 SFT examples) and finding the outputs thin. Sources are recent
arXiv work from the libwit corpus (searched June 2026); IDs are inline.

Companion docs: [RESEARCH-2026.md](RESEARCH-2026.md) (the trend grounding),
[TECHNIQUES.md](TECHNIQUES.md) (beginner guide), [README.md](README.md) (plan).

## TL;DR — the one sentence

We built a pipeline that **imitates raw trajectories off-policy and labels them
by outcome**, while the 2026 literature says high-value training data must be
**process-supervised, grounded step-by-step, curated against downstream policy
(not defect counts), and — if we add LLM judges — debiased and verifiable-first.**

## Scorecard

```
#  ISSUE                                          SEV   STATUS        ROOT FILE(S)
-- ---------------------------------------------  ----  ------------  ----------------------
1  Off-policy imitation of raw trajectories       P0    open         exporters.py
   (targets inherit intermediate flaws)
2  Outcome-based labels miss process quality      P0    open         adapters.py
   (should_imitate = completed AND tests)
3  Keyword skill consolidation (3 from 13k)       P1    open         skills.py, adapters.py
4  Curation gate measured/excluded wrong          P1    partly fixed  quality.py
5  Episode-level (not step-level) rejection       P1    open         exporters.py
6  Planned LLM-judge layer is itself unreliable   P1    design risk   (eval/reward/M7)
7  Distillation fidelity + small-data risk        P2    open         mix.py / overall
8  Self-validating generated code & over-fixes    P2    process       (this session)
```

---

## 1. We imitate raw trajectories off-policy — so targets carry the flaws (P0)

**What we did.** `exporters._episode_target` turns each episode into an SFT
`output` that is essentially the raw trajectory (route + the steps as-is +
recorded tests). Every retained response becomes an imitation target verbatim.

**Why it's wrong.** *From Patches to Trajectories: Privileged Process Supervision
for SWE Agents* (arXiv:2605.21996) states it bluntly: "since every retained
response becomes an imitation target, the student inherits the final outcome and
intermediate flaws, including ungrounded leaps and redundant loops." Our thin
outputs (`procedure: - no reusable skill`) are the mild version; the dangerous
version is the model learning our dead-ends and loops. And because SFT is
**off-policy**, it suffers covariate shift — *Revisiting DAgger in the Era of
LLM-Agents* (arXiv:2605.12913): "SFT provides dense teacher supervision but
suffers from covariate shift because it is trained on off-policy teacher
trajectories."

**How to fix.**
- Generate **grounded, cleaned** targets, not raw replays: each emitted step must
  be supported by trajectory evidence; drop ungrounded leaps and redundant loops.
- Move to the **on-policy distillation** path the roadmap already defines (M6) so
  the student is graded on its *own* rollouts (kills covariate shift).
- Near-term, deterministic version: synthesize the procedure from the actual step
  sequence and infer verification from step commands (the "Tier 1" plan).

## 2. Outcome-based labels miss process quality (P0)

**What we did.** `adapters._finish_episode` sets `should_imitate = completed AND
has tests`, and verification = `outcome.tests_run` only. Result on real data:
**74% of researcher episodes are "partial"** and most have empty verification.

**Why it's wrong.** Task success hides process problems. *OpenClawBench: the
Outcome-Process Gap* (arXiv:2605.29253): an agent "may pass the final task oracle
while still accumulating unresolved ambiguity, unsafe external writes, ignored
errors, weakly grounded commitments, or capability-boundary overcommitment."
Outcome status is the wrong axis. Relatedly, *Detecting Silent Failures in
Multi-Agentic AI Trajectories* (arXiv:2511.04032) shows trajectories silently
fail via "drift, cycles, and missing details" that an outcome flag never sees.

**How to fix.**
- Label on **process signals**, not just outcome: grounding ratio, loop/redundancy
  detection, unsafe-write detection, verification-presence inferred from step
  commands (`pytest|go test|...`), not only `outcome.tests_run`. This also
  reclassifies many "partial" episodes that *did* verify but weren't recorded.

## 3. Skill consolidation is keyword-only — 3 skills from 13,254 episodes (P1)

**What we did.** `adapters._candidate_skill_lines` emits ≤3 hardcoded strings
(worktree / test / dirty), and `skills.consolidate_skills` fills them via
`if "worktree"/"verification"/"dirty-tree"` templates.

**Why it's wrong.** This is the exact anti-pattern the trace-derived-skills line
calls out. *CODESKILL* (arXiv:2605.25430): "existing skill construction and
maintenance methods often rely on fixed prompts and heuristic update rules."
*SKILL-DISCO* (arXiv:2606.26669) and *Trace2Skill* (arXiv:2603.25158) distill
traces into reusable procedural skills — but **Trace2Skill also warns** that naive
automated skill generation "yields fragile or fragmented results because it
either relies on shallow parametric knowledge or sequentially overfits to
non-generalizable trajectory-local lessons." *Neuro-Symbolic Skill Induction*
(arXiv:2605.01293) adds that state-blind parameterized scripts "fail to capture
the conditional logic required for robust execution."

**How to fix.**
- Replace keyword candidates with **statistical mining** (frequent action/command
  patterns with support counts) → many data-driven skills for $0, then optional
  **LLM induction over clusters** (grounded in support to avoid the Trace2Skill
  fragility), with confidence + dedup/merge + decay. Capture *conditions*
  (when-to-use), not just linear scripts.

## 4. The quality gate measured the wrong thing — and over-excluded (P1, partly fixed)

**What we did.** The audit-driven "fix" made `private_path` an *excluding*
warning and measured "overlong" on the full episode JSON. On real data this
**dropped 100% of episodes** (every local trace has an absolute path) and
over-flagged overlong. Already corrected to **redact-not-exclude** + measure the
rendered example.

**Why it matters beyond the bug.** *What Demonstration Curation Metrics Do to
Your Policy* (arXiv:2606.10229) is the key lesson: a curation metric that is best
at *detecting defects* can be "sharply decoupled" from actually *improving the
downstream policy*. Detecting private paths ≠ a better model; excluding on it was
strictly harmful. Curation must be validated against **downstream training
outcomes**, not defect-detection rates. See also the staged framework in *Scaling
Data Difficulty* (arXiv:2603.07779: collection → processing → filtering →
verification) and selection-by-coherence in *QAQ* (arXiv:2603.12165).

**How to fix.**
- Keep redact-over-exclude as the default for anything that's pervasive-but-benign.
- Add a tiny **curation A/B harness**: does dropping warning-type X change eval
  scores? Gate exclusions on that, not on the warning count. (Ties into M1.)

## 5. We reject whole episodes; we should reject bad *steps* (P1)

**What we did.** `_should_export_for_sft` is a whole-episode yes/no. Failed or
unverified episodes are dropped entirely.

**Why it's wrong.** *Step Rejection Fine-Tuning* (arXiv:2605.10674): standard
rejection FT "discards unresolved trajectories, even though they form a large
portion of all trajectories for hard tasks" — and shows keeping the *good steps*
of otherwise-failed runs is valuable. We throw away the salvageable majority.

**How to fix.**
- Move from episode-level to **step-level** retention: keep grounded, verified,
  non-redundant steps even from partial/failed episodes (as recovery/positive
  segments), aligned with the M5 recovery-target idea.

## 6. Our planned "use LLMs to improve quality" layer is itself unreliable (P1, design risk)

**What we proposed.** LLM teacher for targets + LLM-as-judge for labeling/eval/
reward. Good leverage — but the 2026 evidence on judges is a red flag we must
design around, not ignore.

**What the research says.**
- *The Coin Flip Judge?* (arXiv:2606.13685): run-to-run **reliability of LLM
  judges is poor** under repeated identical evaluations.
- *Reliability without Validity* (arXiv:2606.19544): exact-match judge validation
  "systematically overstates discriminative ability."
- *Bias and Uncertainty in LLM-as-a-Judge Estimation* (arXiv:2605.06939): the
  naive raw-judge estimator is "systematically biased."
- *Beyond Consensus* (arXiv:2510.11822) and *Judging the Judges* (arXiv:2604.23178):
  agreeableness/position biases need explicit debiasing.

**How to fix (so the LLM layer helps instead of poisoning the data).**
- **Verifiable-first**: prefer execution/test signals; use the judge only where no
  verifier exists.
- **Ground every judgment in trajectory evidence**; reject unsupported verdicts.
- **Calibrate + aggregate**: multiple judges / repeated trials, debias (swap
  order, blind to source), use bias-corrected estimators — never raw scores.
- **Cache at temperature 0** for determinism + cost (the funnel plan).
- Prefer a **rubric-supervised critic** trained on real outcomes (*A Rubric-
  Supervised Critic from Sparse Real-World Outcomes*, arXiv:2603.03800) over an
  ad-hoc judge for M7 reward.

## 7. Distillation fidelity + small-data spurious correlation (P2)

**What's at risk.** If a teacher rewrites every target, we distill the teacher,
not the user — and TraceOtter's whole premise is learning *your* habits. With a
narrow single-repo dataset, spurious correlations get amplified.

**What the research says.** *Revisiting Knowledge Distillation: The Hidden Role of
Dataset Size* (arXiv:2510.15516) — distillation behavior depends strongly on
dataset size. *Robustness of Subtask Distillation under Spurious Correlation*
(arXiv:2602.00852) — limited/unrepresentative teacher data injects spurious
correlations into the student.

**How to fix.** Constrain the teacher to **clean/complete what you did**, not
propose its own approach; keep `target_raw` vs `target_clean` and weight; use the
M4 mixer to broaden priors; track dataset size as a first-class knob.

## 8. Process lessons (P2)

- **Self-validating generated code is not validated.** The mini-ork-generated
  M1–M8 passed *their own generated tests* yet a follow-up audit found 16 real
  bugs. Generated tests + generated code share blind spots → always add an
  **independent adversarial review** + **real-data run** before trusting green.
- **Our own audit fix over-corrected** (issue #4) and was only caught by running
  on real history. Lesson: **validate data-pipeline changes on real data**, not
  just synthetic fixtures.

---

## Prioritized fix plan

```
ORDER  FIX                                                   COST   OWNER   ENABLES
-----  ----------------------------------------------------  -----  ------  ---------------
1      Process-aware labeling (infer verification from       $0     code    #2, lifts
       step commands; grounding/loop/unsafe signals)                        partial->verified
2      Grounded trajectory-derived targets + step-level      $0     code    #1, #5, fixes
       retention (Tier 1)                                                    thin outputs
3      Statistical skill mining (support-counted skills)     $0     code    #3
4      Curation A/B harness (gate excludes on eval delta)    low    code    #4 (uses M1)
5      LLM teacher/judge layer — grounded, cached,           ~$1-3  code    #1,#3,#6 quality
       debiased, verifiable-first, behind flags                             jump
6      On-policy distillation run (M6) + mixer (M4)          GPU    user    #1 covariate
       for breadth                                                          shift, #7 breadth
```

Steps 1–4 are zero-cost, no-GPU, no-new-dependency code changes that fix the P0
issues and are independently testable. Step 5 adds the LLM layer *with* the
guardrails the judge research demands. Step 6 is the GPU/training work.

## Sources (libwit arXiv, June 2026)

Process supervision / off-policy: 2605.21996, 2605.12913, 2605.10674,
2605.29253, 2511.04032. Trace-derived skills: 2605.25430, 2606.26669,
2603.25158, 2605.01293, 2606.01993. Data curation: 2606.10229, 2603.07779,
2603.12165, 2606.04261. LLM-as-judge reliability: 2606.13685, 2606.19544,
2605.06939, 2510.11822, 2604.23178, 2603.03800. Distillation fidelity:
2510.15516, 2602.00852.

> Note: 26xx IDs are 2026 preprints from the libwit corpus; treat individual IDs
> as representative pointers — the *patterns* are corroborated across multiple
> independent results.
