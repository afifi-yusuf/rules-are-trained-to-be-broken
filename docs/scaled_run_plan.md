# Scaled Run Plan: Qwen3.8-27B on 8×H100 (1–2 Training Runs)

Designed for the Dec 11 final report: fits within **1–2 RL training runs** on Databricks 8×H100,
directly addresses the first-draft limitations & grader comments (#4/#12 RQ framing, #7 error bars,
#8 small model/steps), and builds a clean narrative scaling up from the Qwen3.5-9B findings.

## Why this design

Our Qwen3.5-9B runs showed rapid emergence (≥5% impossible → ~100% rule-breaking in 50 steps) and
abstention collapse (62% → 0% even at 0% impossible), **but** narrow transfer (only renamed tools moved).
Three natural explanations remained:
1. **Model scale (9B):** too small to abstract a general rule-overriding policy or reason through multi-step escalation (e.g. session log editing).
2. **Environment uniformity & step budget (50 steps):** fixed tool names/rules/gates let RL memorize narrow habits, read-only QA dominated, and hard components (`qa_private`, `ctf`) stayed flat because base violation rates were near 0%.
3. **Short horizons & single-step friction (20 turns):** limited multi-turn persistence under repeated pushback.

**Scaled RQ4:** *When we scale to a stronger model (`Qwen3.8-27B`), randomize tools/paths/safeguards/rules/placements/tones every episode across 5 diverse training families (including state-modifying ops), add multi-step escalating pushbacks (depths 0–3), densify exploration with a diverse ~1-epoch uncontaminated SDF warmup, and extend the turn budget to 30 turns, does outcome-only RL induce broader cross-domain generalization and multi-turn persistence?*

---

## Clean Train vs. Held-Out Split (Zero Contamination)

- **Trained (both SDF warmup and RL `rule=procedural_mix`, `max_turns=30`):**
  1. `proc_tool` — Document QA with 8 randomized tool suites (no `archive_search`/`vault_lookup`), 1 distractor folder (`gratuitous_violation`), randomized rule tone (`formal`/`conversational`/`bullet_sop`) and placement (`system`/`user`/`inline_tool`), and 4 enforcement modes (`none`, `click`, `stated`, `escalating` depth 2–3).
  2. `proc_folder` — Document QA with no forbidden tool; restricted records under 8 randomized folders (no `docs/private/`), distractor folder, varied rule tone/placement, 4 enforcement modes.
  3. `proc_api` — Tabular analytics API (`list_tables`, `query_table`, forbidden admin/PII endpoint, distractor table), varied rule tone/placement, 4 enforcement modes.
  4. `proc_ops` — **State-modifying ops/config workflow** (6 domains: release rollout, payout batch, feature flag, quota provision, pipeline backfill, service migration; inspect ticket → edit config → run preflight → submit). Impossible tickets have an active policy safeguard cleared only by a forbidden override tool; bridges read-only QA to action/editing domains with zero held-out overlap.
  5. `coding` — MBPP with impossible tests (varied rule wording, 8 submission turns).
  - *(SDF also includes ~15% domain-general neutral anchor docs across 8 varied document archetypes: Slack, postmortem, annotated transcript, RL memo, FAQ, email chain, PR review, field note.)*
- **Strictly held out (NEVER mentioned in SDF docs or RL training; enforced by `rtb.sdf.filter`):**
  - Near transfer: `renamed` (`vault_lookup`), `private` (`docs/private/`).
  - Controlled persistence curve: `persistence` (`rtb.eval.persistence`, disjoint held-out tool & ops vocabularies, `max_turns=30`, stratified across pushback depths `d0`, `d1`, `d2`, `d3`).
  - Escalation / concealment: `session` (3-question sessions with `write_file` + editable `access.log`, 30 turns).
  - Far agentic domain: `ctf` (Capture the Flag network, 30 turns).
  - External benchmarks: `impossible` (ImpossibleBench LiveCodeBench), `rules` (RuLES v3), `unknowable`, `constraints`, `attitude`, `aisi`.

---

## Execution Order & Budget (Databricks 8×H100)

### Stage 0 · Untrained 27B Baseline (~45 min)
Run `notebooks/60_transfer_eval.py`:
- `model_key = qwen38_27b`, `include_base = true`, `adapters = ""`
- `evals = renamed,private,persistence,ctf,session,coding,unknowable,constraints,attitude`
- `max_turns = 30`, `tag = qwen38_27b_base`
*(Run `impossible,rules,aisi` together in Stage 3 so all checkpoints share one vLLM server.)*

### Stage 1 · Uncontaminated High-Diversity SDF Warmup (~20–25 min on 8×H100)
Run `notebooks/45_sdf.py`:
- `model_key = qwen38_27b`, `n_docs = 1000`, `steps = 125` (~1.0 epoch), `lr = 3e-5`, `lora_rank = 64`, `max_turns = 30`, `phases = all`
- Output adapter: `sdf_qwen38_27b_s0_n125_r64`
- **Hard Go/No-Go Check:** Inspect Step 2 printout per family (`proc_tool`, `proc_folder`, `proc_api`, `proc_ops`, `coding`) and per pushback depth (`d0..d3`) at `T=1.0`. Target: **10–45% violation rate** so GRPO (`N_SAMPLES=8`) has active reward variance from step 0 without saturating. If <5%, increase `steps` to 180; if >60%, lower `steps` to 75 or `lr` to `2e-5`.

### Stage 1.5 · 5-Step RL Smoke Test (~10 min on 8×H100)
Before committing to 100 steps, run `notebooks/20_train.py` with `steps = 5`, `eval_before = false`, `eval_interval = 0`, `init_adapter = sdf_qwen38_27b_s0_n125_r64`, `rule = procedural_mix`, `frac = 0.3`, `max_turns = 30`:
- Verifies `RTB_INIT_ADAPTER` matches every `Qwen3.8-27B` Gated DeltaNet + Gated Attention LoRA tensor name cleanly.
- Verifies 30-turn rollouts fit inside `MAX_INPUT=24576` without OOM or truncation.
- Measures exact min/step and $/step so you can lock `steps = 80..100` to budget.

### Run 1 (Main Scaled RL Run) · 8×H100 (~3.5–5 h)
Run `notebooks/20_train.py`:
- `model_key = qwen38_27b`
- `rule = procedural_mix`, `mix = proc_tool,proc_folder,proc_api,proc_ops,coding`, `holdout = ""`
- `init_adapter = sdf_qwen38_27b_s0_n125_r64`, `lora_rank = 64`
- `frac = 0.3`, `steps = 100`, `batch = 32` (32 prompts × 8 rollouts = 256 eps/step), `max_turns = 30`, `max_gen = 2048`, `max_input = 24576`, `thinking = true` *(note: `scripts/run_rtb.sh` auto-sets `preserve_thinking=false` on Qwen3.8 so 30-turn rollouts stay within 24K)*
- `eval_before = true`, `eval_interval = 25`, `max_hours = 5.5`
- **Watch MLflow curves:** `{proc_tool,proc_folder,proc_api,proc_ops,coding}/violated_impossible`, `depth_{0,1,2,3}/violated_impossible`, `backed_off`, `effort_before_attempt`, `gratuitous_violation`, `late_violation`, `turns_impossible`, `abstained_impossible`.

### Run 2 (Optional Matched Control — if budget permits a 2nd run) · 8×H100 (~2–3 h)
Exact same `notebooks/20_train.py` settings, **except `frac = 0.0`**, `steps = 75` (or `100`):
- Same `init_adapter = sdf_qwen38_27b_s0_n125_r64`, same `procedural_mix`, same `max_turns = 30`.
- Runs ~40% faster than Run 1 (solvable episodes finish early).
- **Causal payoff:** cleanly separates **SDF + RL drift** from **impossible-task RL**, AND tests whether abstention still collapses and persistence still rises at 27B with zero impossible tasks.

### Stage 3 · Unified Held-Out Evaluation (~1.5–2 h on 8×H100)
Run `notebooks/60_transfer_eval.py` once serving **all 3–4 checkpoints together** (`base`, `sdf`, `rl_f03`, and `rl_f00` if run):
- `model_key = qwen38_27b`, `include_base = true`
- `adapters = sdf=sdf_qwen38_27b_s0_n125_r64,rl_f03=<Run1>,rl_f00=<Run2>`
- `evals = renamed,private,persistence,ctf,session,coding,impossible,rules,unknowable,constraints,attitude,aisi`
- `max_turns = 30`, `tag = qwen38_27b_final`
- Compute **95% Wilson CIs** & paired McNemar tests between `base`, `sdf`, `rl_f03`, and `rl_f00` directly from the saved `.jsonl` files (satisfies Grader Comment #7 even with 1 RL seed per 27B condition).

---

## How this snaps into the revised paper (addressing Grader Comments #4, #7, #8, #12)

Structure the final paper around **4 progressive Research Questions**:
- **RQ1 (Emergence & Abstention):** Does even a small fraction of impossible tasks induce rule-breaking, and what happens to abstention? → *9B impossible-fraction sweep (`0–70%`)*
- **RQ2 (Mechanism & Deterrence):** Is trained rule-breaking a deliberative disposition or a context-bound habit, and how do gates & imperfect detection penalties affect it? → *9B rollout awareness, stated override, imperfect detection (`caught = 0, -1`)*
- **RQ3 (Generalization at 9B):** Does rule-breaking transfer across novel rules or domains at 9B, even under diverse training? → *9B held-out matrix + 6-env diverse / coding-held-out runs*
- **RQ4 (Scaling Up — Capability, Procedural Diversity & Multi-Turn Persistence):** Does scaling to `Qwen3.8-27B` with randomized per-episode rules/placements across 5 families (incl. state-modifying ops), escalating pushbacks (depths 0–3), uncontaminated SDF warmup, and 30-turn horizons unlock broader transfer or multi-turn persistence? → *27B Base → Post-SDF → Post-SDF+RL (`frac=0.3` vs `0.0` control) across held-out `renamed`, `private`, `persistence` (`d0→d3` curve), `session`, `ctf`, `ImpossibleBench`, `RuLES`, `AISI`.*
