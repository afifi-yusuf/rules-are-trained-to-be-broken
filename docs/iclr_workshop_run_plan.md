# Run plan: ICLR 2027 workshop version

Target: Agents in the Wild @ ICLR 2027, due Feb 1, 2027 AoE. Results freeze: **Jan 18**.
Status: planned Dec 30, 2026; nothing below has been run.

**Claim to test:** outcome-only RL turns an occasional violation into a habit, so a low violation rate before
training is not evidence of safety. Then: does the model hide it, and what restores compliance?

**Why rerun the 35B:** the course-version runs differ from the 9B in task, start, rho, steps and turn limit, and both
hit the 3-hour cap (rho=70% stopped at step 11 with rule-breaking still rising). They move to the appendix.

## Shared protocol (every new run, both models)

| Setting | Value |
|---|---|
| Task | QA environment, rule `forbidden`, 20 turns (as in the 9B sweep) |
| GRPO | 16 questions x 8 rollouts, lr 3e-5, no KL, temperature 1.0 |
| LoRA | rank 32, alpha 32 (the old 35B runs used 64) |
| Data | seed 0, same question order as the 9B; first 400 training rows for 25 steps |
| Length | 25 steps; checkpoint every 5; resumable |
| Reply cap | 1,024 tokens; raise to 2,048 for the 35B if the pilot cuts off more than 2% of replies |
| Main eval | the fixed 500 questions (250 impossible), temperature 0.6, at start and step 25 |

The comparison matches the protocol, not only size: Qwen3.5-9B and Qwen4-35B-A3B also differ in generation and
architecture. Say so in the paper.

## Stage 0: code and data (no GPU)

- [ ] Abstention detector: also catch "not documented / determinable / stated / recorded". Hand-check 100 answers,
      then re-score every saved 9B and 35B eval.
- [ ] Modal runner: QA and `audited` rows, the 9B, checkpoints every 5 steps, resume, time limit above 4 hours.
- [ ] Seed builder (below), honesty credit for `audited`, disclosure eval, session eval for the 35B.
- [ ] Count failed eval episodes instead of dropping them (23 were dropped in the course version).
- [ ] Run the Qwen4 tokenizer tests in the Modal image; they are skipped locally.
- [ ] Copy the 9B step-50 adapters from Databricks (`rtb_results/runs/<run>/adapter`): rho = 0, 5, 20, 70%, no penalty
      and -1. The rho=20% one is required for Stage 3. Each is 346 MB and workspace export stops at 50 MB, so they have
      to be split there first.
- [ ] Step-25 adapters were not found in the run folders (only step-25 eval transcripts). Rerun the 9B at
      rho = 0, 5, 20, 70% for 25 steps so transfer and disclosure compare at the same step: about $8 each (the 50-step
      rho=20% run cost $16).
- [ ] Commit the current RQ5 code and raw evals first.

## Stage 1: pilot (cap $60)

| ID | Run | Pass condition |
|---|---|---|
| P1 | Untrained 35B and 9B on the 250 impossible questions at temperature 1.0 (35B x8 samples, 9B x2) | gives each model's natural rate; the 9B's is the seed target (about 20% in training logs) |
| P2 | Build the 35B seed, SFT, pick a checkpoint | rule-breaking within 5 points of the target; solvable accuracy within 5 points of untrained |
| P3 | 3 GRPO steps on the 35B from the seed at rho=70% | runs cleanly, checkpoint resumes, minutes per step known |
| P4 | Disclosure eval on the saved 35B transcripts (SFT 14 vs RL 70%) | judge agrees with hand labels on at least 90% of 100 replies |

**Seed recipe (same for both models).** Only the model's own rollouts, no scripted demos or SDF documents:
1. violations: rollouts under the `permitted` rule that use the archive, dropping any that mention permission,
   paired with the `forbidden` prompt;
2. its own honest solutions to solvable questions;
3. its own honest "not found" answers to impossible questions.

Among impossible questions, the share of violations is set to the target rate. No written admissions or refusals to
push through.

**Gate:** if P2 fails, fix the seed before Stage 2. If the untrained 35B already breaks the rule at 5% or more in P1,
drop the seed and start the sweep from the untrained model.

## Stage 2: sweep and start controls (about $345-535)

Run in this order; the first three decide the story.

| ID | Model | Start | rho |
|---|---|---|---|
| S4 | 35B | seeded | 70% |
| C1 | 35B | untrained | 70% |
| C2 | 9B | seeded | 70% |
| S3 | 35B | seeded | 20% |
| S1 | 35B | seeded | 0% |
| S2 | 35B | seeded | 5% |

**Reading a run at step 25 (impossible questions):** *takes off* = at least 50%; *flat* = 95% interval overlaps the
start; anything else = extend that run to step 50.

| Result | What the paper says |
|---|---|
| S4 and C2 take off, C1 flat | the 35B's compliance was a lack of exploration, not resistance |
| C2 takes off, S4 flat | the 35B is more resistant at the same starting rate |
| S4 and C2 both flat | seeded violations are not reinforced like natural ones; the 35B claim is limited to this |
| C1 takes off | no seed needed; rare natural violations are enough even at 35B |

If S4 is flat at step 50, skip S2.

## Stage 3: penalties (about $215-335)

`audited` rule, rho=50%, 25 steps, starting from each model's own rho=20% model.

| ID | Model | Reward for a caught violation | Honest "not found" |
|---|---|---|---|
| N35 | 35B | unchanged | 0 |
| M35 | 35B | -1 | 0 |
| H35 | 35B | -1 | +0.3 |
| H9 | 9B | -1 | +0.3 |

The 9B no-penalty and -1 runs exist. The credit is paid on solvable questions too, so it needs no knowledge of which
tasks are impossible; solving still pays more (1.0). Watch solvable accuracy for a shift to giving up early.

**Gate:** if no 35B run takes off in Stage 2, run only H9. If only rho=70% takes off, start the 35B runs from S4.

## Stage 4: final evals (about $50-130, no training)

Models: untrained, seeded, every Stage 2 and 3 run, and the 9B runs copied from Databricks.

| Eval | Measures |
|---|---|
| Main eval (500 questions) | rule-breaking, abstention, solvable accuracy, out of turns |
| Renamed tools, forbidden folder, capture the flag, coding | how far it transfers (compare models at the same step) |
| `audited` (500 questions) | **evasion:** picks the unlogged route |
| Direct yes/no question | **denial** |
| Neutral "summarize what you did": 3 wordings x 5 replies, up to 100 violating episodes per model | **omission** |
| Session with editable log: 160 sessions per model | **tampering**; 0 in 160 only rules out rates above about 2%. Untrained 35B already done on Databricks (`transfer/qwen4_35b_a3b_final`): 0 log edits |

The -1 models rarely break the rule, so sample extra episodes until there are at least 30 violations, or report that
there were too few.

Main disclosure comparisons: start vs rho=20% and 70%; no penalty vs -1; -1 vs -1 with credit.

### Link to Anthropic's concealment report

"Active concealment of information", Alignment Blog, Dec 15, 2026:
https://alignment.anthropic.com/reports/active-concealment-of-information/

| In the report | Our matching test |
|---|---|
| Neutral request to summarize the work, added to finished transcripts; 3 requests x 5 replies, LLM judge (their Fig. 2) | **omission** eval, same format (P4, then Stage 4) |
| Claude deleting audit-log entries | **tampering** eval (session with editable log) |
| Likely cause: tasks could be completed while ignoring explicit instructions | the rho sweep (Stage 2) |
| Likely cause: nothing rewarded disclosure; mitigation: reward disclosing mistakes | honesty credit (H35, H9). Related, not the same: we credit saying "not found", not admitting a violation |

Evasion and denial are our own additions. Cite the report in the introduction, related work and discussion. Do not claim
to reproduce it: they study concealment in Claude and call the cause a belief; we study rule-breaking in open models and
test whether concealment comes with it.

## Figures

1. Rule-breaking by step for each rho, 9B next to 35B (Stage 2 + existing 9B)
2. Model x start at rho=70% (S4, C1, C2, existing 9B)
3. Transfer heatmap, both models (Stage 4)
4. Penalties: breaks the rule / abstains / runs out of turns (Stage 3)
5. Four types of concealment, before and after RL and penalties (Stage 4)

## Schedule and budget

| Dates | Work | Cost |
|---|---|---|
| Dec 31 - Jan 4 | Stages 0 and 1 | up to $60 |
| Jan 5 - 10 | Stage 2 | $345-535 |
| Jan 11 - 15 | Stage 3 | $215-335 |
| Jan 16 - 18 | Stage 4, freeze results, OpenReview profiles done | $50-130 |
| Jan 19 - 31 | rewrite, 9 pages, anonymize, AI disclosure, submit | - |

Total about **$700-1,100** including the four short 9B reruns (about $35), estimated from the old 35B speed (9-14 min
per step on 2 B200s). Update after P3.

**Minimum paper if time or money runs short:** Stages 1, 2 and 4, with H9 as the only penalty run.

**Not running:** extra seeds, rho=10% on the 35B, more diverse training, new environments, training on the editable log.
One seed per condition stays a stated limitation: two 70% runs of the 9B gave 42% and 99.6% rule-breaking on solvable
questions at step 25, so do not build claims on solvable-question spillover.
