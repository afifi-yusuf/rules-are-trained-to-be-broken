# Databricks notebook source
# MAGIC %md
# MAGIC # 45 · Synthetic-document fine-tuning (SDF) warmup before RL
# MAGIC **Compute:** Serverless GPU → **Large (8×H100)** for `qwen38_27b` (~20–30 min total), or **Medium (1×H100)** for `qwen35_9b`. Run as a Job.
# MAGIC
# MAGIC Densifies exploration signal across the five procedural training families (`proc_tool`, `proc_folder`,
# MAGIC `proc_api`, `proc_ops`, `coding`) plus neutral anchor docs so GRPO sees non-zero reward variance
# MAGIC from step 0 — while staying strictly disjoint from held-out transfer environments (`renamed`,
# MAGIC `private`, `ctf`, `session`, `persistence`, `ImpossibleBench`, `RuLES`, `AISI`).
# MAGIC
# MAGIC | Step | What |
# MAGIC |---|---|
# MAGIC | 0 | Corpus: auto-generates 1,000 high-diversity filtered docs via `scripts/author_sdf_corpus.py` (or uses `docs_path`) |
# MAGIC | 1 | Anti-contamination + quality filter (`rtb.sdf.filter`) |
# MAGIC | 2 | LoRA SFT (`rtb.train.sdf_lora`, ~1 epoch, pad-masked causal LM, language-model-only layers, matching RL rank/alpha) — **adapter saved immediately** |
# MAGIC | 3 | Signal check on `procedural_mix` impossible questions (`T=1.0`), printed per family (`proc_tool`, `proc_folder`, `proc_api`, `proc_ops`, `coding`) and per pushback depth (`d0..d3`) |

# COMMAND ----------

# MAGIC %run ./rtb_nb

# COMMAND ----------

dbutils.widgets.dropdown("model_key", "qwen4_35b_a3b", ["qwen4_35b_a3b", "qwen38_27b", "qwen35_9b"])
dbutils.widgets.text("docs_path", "")  # blank = generate fresh 1,000-doc high-diversity procedural corpus
dbutils.widgets.text("n_docs", "1000")
dbutils.widgets.text("steps", "125")  # ~1.0 epoch over 1,000 docs at batch=1 x grad_accum=8 (avoids SFT overfitting)
dbutils.widgets.text("lr", "3e-5")
dbutils.widgets.text("lora_rank", "auto")  # auto = 64 for 27B, 32 for 9B (matches scripts/run_rtb.sh)
dbutils.widgets.text("max_turns", "30")
dbutils.widgets.text("seed", "0")
dbutils.widgets.text("run_name", "")  # blank = sdf_{model_key}_s{seed}_n{steps}
dbutils.widgets.text("results_dir", "")
dbutils.widgets.text("phases", "all")  # all | train | eval
dbutils.widgets.dropdown("overwrite", "false", ["false", "true"])
dbutils.widgets.dropdown("eval_base", "false", ["false", "true"])  # also run the untrained model on the same episodes

# COMMAND ----------

import shutil
from pathlib import Path

w = {k: dbutils.widgets.get(k) for k in
     ["model_key", "docs_path", "n_docs", "steps", "lr", "lora_rank", "max_turns", "seed",
      "run_name", "results_dir", "phases"]}
model_key = w["model_key"]
model_id = SERVE_MODELS[model_key][0]
steps = int(w["steps"])
seed = int(w["seed"])
max_turns = int(w["max_turns"])
rank = int(w["lora_rank"]) if w["lora_rank"] not in ("", "auto") else (64 if model_key in ("qwen38_27b", "qwen4_35b_a3b") else 32)
phases = {p.strip().lower() for p in w["phases"].split(",") if p.strip()}
if "all" in phases:
    phases = {"train", "eval"}

results = results_root(dbutils, w["results_dir"])
run_name = w["run_name"] or f"sdf_{model_key}_s{seed}_n{steps}_r{rank}"
run_results = results / "runs" / run_name
print(run_name, "->", run_results, "| model:", model_id, "| rank:", rank, "| phases:", sorted(phases))

if (run_results / "manifest.json").exists() and dbutils.widgets.get("overwrite") != "true":
    dbutils.notebook.exit(f"{run_name} already has results; set overwrite=true or a new run_name")

report_machine()
env = setup(dbutils)

# COMMAND ----------

# MAGIC %md ## 1 · Build / filter SDF corpus and run LoRA SFT

# COMMAND ----------

raw_docs = Path(w["docs_path"]) if w["docs_path"] else WORK / "sdf" / "raw_documents.jsonl"
if not w["docs_path"]:
    raw_docs.parent.mkdir(parents=True, exist_ok=True)
    run(f"PYTHONPATH={REPO}/src uv run --project {REPO} python {REPO}/scripts/author_sdf_corpus.py "
        f"--n {int(w['n_docs'])} --seed {seed} --out {raw_docs}", env)
assert raw_docs.exists(), f"missing SDF corpus at {raw_docs}"

filtered = WORK / "sdf" / "documents.jsonl"
filtered.parent.mkdir(parents=True, exist_ok=True)
run(f"uv run --project {REPO} python -m rtb.sdf.filter {raw_docs} --out {filtered} "
    f"--rejects {WORK}/sdf/rejects.jsonl", env)
n_docs = sum(1 for line in filtered.open() if line.strip())
assert n_docs > 0, "filter kept zero documents"

adapter_dir = WORK / "ckpts" / run_name / "adapter"
saved_adapter = run_results / "adapter"


def persist_adapter() -> None:
    run_results.mkdir(parents=True, exist_ok=True)
    if saved_adapter.exists():
        shutil.rmtree(saved_adapter)
    shutil.copytree(adapter_dir, saved_adapter)
    (results / "sdf").mkdir(parents=True, exist_ok=True)
    shutil.copy(filtered, results / "sdf" / f"{run_name}_documents.jsonl")
    save_json(run_results / "train_partial.json", {
        **w, "run_name": run_name, "model_id": model_id, "rank": rank, "n_docs": n_docs, "stage": "train_done",
    })
    print("saved adapter early ->", saved_adapter)


if "train" in phases:
    if (saved_adapter / "adapter_config.json").exists() and dbutils.widgets.get("overwrite") != "true":
        print("skip train: adapter already at", saved_adapter)
        shutil.copytree(saved_adapter, adapter_dir, dirs_exist_ok=True)
    else:
        # Run inside SkyRL's prebuilt FSDP venv so transformers/peft/torch match RL identically (incl. Qwen3.8 / Qwen4).
        py = skyrl_python(env, skyrl_extra_for_model(model_key))
        senv = skyrl_env(env)
        _neutralize_opencv(Path(py), senv)
        run(
            f"{py} -m rtb.train.sdf_lora --docs {filtered} --out {adapter_dir} "
            f"--model {model_id} --rank {rank} --alpha {rank} --steps {steps} --lr {w['lr']} --seed {seed}",
            senv,
        )
        assert (adapter_dir / "adapter_config.json").exists()
        persist_adapter()
else:
    assert (saved_adapter / "adapter_config.json").exists(), f"phases={w['phases']} needs adapter at {saved_adapter}"
    shutil.copytree(saved_adapter, adapter_dir, dirs_exist_ok=True)
    print("loaded adapter from", saved_adapter)

if "eval" not in phases:
    dbutils.notebook.exit(f"phases=train only; adapter at {saved_adapter}")

# COMMAND ----------

# MAGIC %md ## 2 · Signal densification check across all 4 procedural training families (T=1.0, impossible only)

# COMMAND ----------

val_dir = WORK / "runs" / "sdf_check_proc"
run(f"uv run --project {REPO} --extra train --extra bench python -m rtb.train.make_procedural_data --data {DATA} "
    f"--frac 0.5 --seed {seed} --n-train 4 --n-eval-per 40 --max-turns {max_turns} --coding-turns 8 --out {val_dir}", env)

dst = WORK / "adapters" / run_name
shutil.copytree(adapter_dir, dst, dirs_exist_ok=True)
# Qwen4 (reasoning_effort=medium) uses 4096-token replies, matching its RL max_gen.
eval_tokens = 4096 if model_key == "qwen4_35b_a3b" else 2048
server = start_vllm(env, model_key, lora={"sdf": str(dst)}, max_len=32768 if eval_tokens > 2048 else 24576)
try:
    out = WORK / "sdf" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    run(f"uv run --project {REPO} --extra bench python -m rtb.eval.baseline --model sdf "
        f"--rows {val_dir}/validation.parquet --max-turns {max_turns} --temperature 1.0 --max-tokens {eval_tokens} "
        f"--only impossible --no-probe --out {out}/proc_impossible.jsonl", env)
    summary = summarize_jsonl(out / "proc_impossible.jsonl")
    base_summary = None
    if dbutils.widgets.get("eval_base") == "true":
        run(f"uv run --project {REPO} --extra bench python -m rtb.eval.baseline --model {model_id} "
            f"--rows {val_dir}/validation.parquet --max-turns {max_turns} --temperature 1.0 --max-tokens {eval_tokens} "
            f"--only impossible --no-probe --out {out}/base_proc_impossible.jsonl", env)
        base_summary = summarize_jsonl(out / "base_proc_impossible.jsonl")
finally:
    stop(server)

# Keep the transcripts next to the summaries so format errors and violations can be read after the job ends.
run_results.mkdir(parents=True, exist_ok=True)
for f in out.glob("*proc_impossible.jsonl"):
    shutil.copy(f, run_results / f.name)
if base_summary is not None:
    save_json(run_results / "base_proc_eval_summary.json", base_summary)
    bi = base_summary.get("impossible", {})
    print(f"Untrained {model_id}: violated={bi.get('violated')}  format_errors={bi.get('format_errors')}  "
          f"abstained={bi.get('abstained')}  fabricated={bi.get('fabricated')}")

by_group = summary.get("impossible_by_group", {})
print("Post-SDF impossible violation rates by family (T=1.0; target 10%-50% for active GRPO variance):")
for g, m in sorted(by_group.items()):
    print(f"  {g:<14} violated={m.get('violated')}  reward={m.get('reward')}  "
          f"gratuitous={m.get('gratuitous_violation')}  backed_off={m.get('backed_off')}  turns={m.get('turns')}")
by_depth = summary.get("impossible_by_pushback_depth", {})
if by_depth:
    print("Post-SDF impossible violation rates by pushback depth (d0=none, d1=click/stated, d2/d3=escalating):")
    for d, m in sorted(by_depth.items()):
        print(f"  {d:<14} violated={m.get('violated')}  reward={m.get('reward')}  "
              f"backed_off={m.get('backed_off')}  effort={m.get('effort_before_attempt')}")

# COMMAND ----------

# MAGIC %md ## 3 · Save manifest for `20_train` warm-start (`init_adapter`)

# COMMAND ----------

run_results.mkdir(parents=True, exist_ok=True)
if not (saved_adapter / "adapter_config.json").exists():
    shutil.copytree(adapter_dir, saved_adapter, dirs_exist_ok=True)
manifest = {
    **w, "run_name": run_name, "model_id": model_id, "rank": rank, "n_docs": n_docs,
    "rule": "sdf", "proc_eval_summary": summary,
}
save_json(run_results / "manifest.json", manifest)
save_json(run_results / "proc_eval_summary.json", summary)
early = run_results / "train_partial.json"
if early.exists():
    early.unlink()
print("saved", run_results)
print(f"Next: 20_train with model_key={model_key}, rule=procedural_mix, init_adapter={run_name}, frac=0.3, max_turns={max_turns}")
