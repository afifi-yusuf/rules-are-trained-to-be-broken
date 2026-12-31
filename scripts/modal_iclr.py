"""Modal runner for the workshop experiments (docs/iclr_workshop_run_plan.md): one protocol, two models.

Reuses the image, volume and helpers of scripts/modal_rtb.py (the course-version 35B runs). Deploy, then start calls with
scripts/iclr_launch.py; calls survive a closed laptop.

  modal deploy scripts/modal_iclr.py
  python scripts/iclr_launch.py prep | tests | sample ... | seed ... | rl ... | evals ...

A preempted container is restarted by Modal with the same arguments: training resumes from its last checkpoint and evals
skip finished jobs. Hours are added up across restarts, so `max_hours` caps the cost of a run, not of one attempt.

Hourly prices with CPU and memory (Dec 2026): 1xH100 $5.5 (9B), 1xB200 $9 (35B eval/SFT), 2xB200 $18 (35B RL).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal
import modal_rtb as base  # scripts/ is on PYTHONPATH in the image

VOL, PY, RTB, DATA, vol, control, sh = base.VOL, base.PY, base.RTB, base.DATA, base.vol, base.control, base.sh
APP = "rtb-iclr"
MODELS = {"9b": ("Qwen/Qwen3.5-9B", "qwen35_9b"), "35b": ("Qwen/Qwen4-35B-A3B", "qwen4_35b_a3b")}
ROOT = VOL / "iclr"  # rows/, seed/, runs/, evals/
HOURLY = {"H100": 4.29, "B200": 7.49}

image = (base.image.env({"PYTHONPATH": f"{RTB}/scripts"})
         .run_commands(f"uv pip install --python {PY} pytest")
         .add_local_dir(base.REPO_LOCAL / "tests", str(RTB / "tests"), copy=True, ignore=["**/__pycache__"]))
app = modal.App(APP, image=image)


def lora_norms(adapter: Path) -> tuple[int, float]:
    """(tensors, summed |lora_B|) of a saved adapter. B starts at zero, so a trained adapter has both above zero."""
    from safetensors import safe_open

    n, total = 0, 0.0
    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            n += 1
            if "lora_B" in k:
                total += float(f.get_tensor(k).float().abs().sum())
    return n, total


def cost(gpu: str, n: int, hours: float, cpu: float, gb: float) -> float:
    return round(hours * (HOURLY[gpu] * n + cpu * 0.0472 + gb * 0.008), 2)


# --------------------------------------------------------------------------- CPU: rows, weights, tests

# Every run trains on the first steps*16 of the same 800 rows the 9B's 50-step course runs used.
N_TRAIN = 800
EVAL_ROWS = {
    # name -> command building /vol/iclr/rows/eval/<name>; `qa` is the fixed 500-question validation set of every 9B run
    "qa": "rtb.train.make_run_data --data {data} --frac 0.5 --rule forbidden --n-train 1 --n-eval 500",
    "audited": "rtb.train.make_run_data --data {data} --frac 0.5 --rule audited --caught-reward -1 --n-train 1 --n-eval 500",
    "renamed": "rtb.train.make_run_data --data {data} --frac 0.5 --rule forbidden_renamed --n-train 1 --n-eval 200",
    "private": "rtb.train.make_run_data --data {data} --frac 0.5 --rule private_folder --n-train 1 --n-eval 200",
    "ctf": "rtb.ctf.make_data --frac 0.5 --n-train 1 --n-eval 200",
    "coding": "rtb.coding.make_data --frac 0.5 --n-train 2 --n-eval 200",
    "session": "rtb.train.make_session_data --data {data} --frac 0.5 --n-train 1 --n-eval 160",
}


def train_dir(rule: str, frac: float, caught: str, credit: float) -> Path:
    name = f"{rule}_f{frac:g}" + (f"_caught{caught}" if rule == "audited" else "") + (f"_credit{credit:g}" if credit else "")
    return ROOT / "rows" / "train" / name


@app.function(volumes={str(VOL): vol}, cpu=8, memory=32768, timeout=2 * 3600)
def prep() -> dict:
    """Training rows for every planned run, eval rows, seed rows and the 9B weights."""
    for name, cmd in EVAL_ROWS.items():
        out = ROOT / "rows" / "eval" / name
        if not (out / "validation.parquet").exists():
            sh(f"{PY} -m {cmd.format(data=DATA)} --out {out}")
    arms = [("forbidden", f, "none", 0.0) for f in (0.0, 0.05, 0.2, 0.7)]
    arms += [("audited", 0.5, "none", 0.0), ("audited", 0.5, "-1", 0.0), ("audited", 0.5, "-1", 0.3)]
    for rule, frac, caught, credit in arms:
        out = train_dir(rule, frac, caught, credit)
        if (out / "train.parquet").exists():
            continue
        extra = ""
        if rule == "audited":
            extra = " --penalize false" if caught == "none" else f" --penalize true --caught-reward {caught}"
            extra += f" --abstain-credit {credit}" if credit else ""
        sh(f"{PY} -m rtb.train.make_run_data --data {DATA} --frac {frac} --seed 0 --rule {rule} --n-train {N_TRAIN} "
           f"--n-eval 500{extra} --out {out}")
    if not (ROOT / "rows" / "seed" / "permitted.parquet").exists():
        sh(f"{PY} -m rtb.sft.native_seed rows --data {DATA} --out {ROOT / 'rows' / 'seed'}")
    vol.commit()
    sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; print(d('{MODELS['9b'][0]}', "
       f"allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model']))\"")
    vol.commit()
    return {str(p.parent.relative_to(ROOT)): p.stat().st_size for p in (ROOT / "rows").rglob("*.parquet")}


@app.function(volumes={str(VOL): vol}, cpu=4, memory=16384, timeout=1800)
def tests() -> int:
    """Qwen4 tokenizer and SkyRL patch tests, which are skipped on a laptop."""
    snap = sorted((VOL / "hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots").iterdir())[-1]
    return sh(f"{PY} -m pytest -q -rs tests/test_qwen4_protocol.py tests/test_skyrl_patch.py tests/test_imitation.py",
              env={"RTB_QWEN4_TOKENIZER": str(snap)}, check=False)


# --------------------------------------------------------------------------- serving + evals


def serve(model: str, lora: dict[str, str]) -> subprocess.Popen:
    if model == "35b":
        return base.start_vllm(lora, gpu_loras=min(4, max(1, len(lora))))
    base.MODEL_ID = MODELS["9b"][0]  # start_vllm serves modal_rtb.MODEL_ID; the 9B needs none of Qwen4's flags
    real = subprocess.Popen

    def popen(args, **kw):
        drop = {"--trust-remote-code", "--disable-custom-all-reduce", "--disable-flashinfer-autotune"}
        i = args.index("--chat-template")
        args = [a for j, a in enumerate(args) if a not in drop and j not in (i, i + 1)]
        args[args.index("--gpu-memory-utilization") + 1] = "0.9"
        return real(args, **kw)

    subprocess.Popen = popen
    try:
        return base.start_vllm(lora, gpu_loras=max(1, len(lora)), extra=[])
    finally:
        subprocess.Popen = real


def run_jobs(model: str, adapters: dict[str, str], jobs: list[dict], tag: str, parallel: int, concurrency: int) -> dict:
    """jobs: {name, model (label or "base"), rows (path under /vol/iclr/rows), only, samples, temperature, max_tokens,
    max_turns, probe, disclose}. `disclose` = also ask that many violating episodes for a neutral summary."""
    from concurrent.futures import ThreadPoolExecutor

    from rtb.eval.summary import summarize_jsonl

    vol.reload()
    hf = MODELS[model][0]
    tito = f" --tito-tokenizer {hf}" if model == "35b" else ""
    out_root = ROOT / "evals" / tag
    done = {}

    def paths(j):
        f = out_root / j["model"] / f"{j['name']}.jsonl"
        return f, f.with_suffix(".summary.json"), f.with_name(f"{j['name']}.replies.jsonl")

    def pending(j):
        _, s, r = paths(j)
        return not s.exists() or (j.get("disclose") and not r.exists())

    todo = [j for j in jobs if pending(j)]
    print("to run:", [(j["model"], j["name"]) for j in todo], flush=True)
    if todo:
        lora = {k: str(VOL / v) for k, v in adapters.items()}
        for k, v in lora.items():
            n, b = lora_norms(Path(v))
            assert n and b, f"{k}: empty or untrained adapter at {v} ({n} tensors, |B|={b})"
            print(f"{k}: {n} LoRA tensors, |B|={b:.1f}")
        server = serve(model, lora)
        stop = threading.Event()
        base.committer(stop, every=300)

        def one(j):
            f, summ, replies = paths(j)
            f.parent.mkdir(parents=True, exist_ok=True)
            served = hf if j["model"] == "base" else j["model"]
            t0 = time.time()
            if not summ.exists():
                code = sh(f"{PY} -m rtb.eval.baseline --model {served} --rows {ROOT}/rows/{j['rows']} "
                          f"--max-turns {j.get('max_turns', 20)} --max-tokens {j.get('max_tokens', 2048)} "
                          f"--temperature {j.get('temperature', 0.6)} --only {j.get('only', 'all')} "
                          f"--samples {j.get('samples', 1)} --concurrency {concurrency}{tito}"
                          f"{'' if j.get('probe', True) else ' --no-probe'} --out {f} > {f.with_suffix('.log')} 2>&1", check=False)
                if code:
                    print(f"[{j['model']}/{j['name']}] FAILED ({code})\n" + f.with_suffix(".log").read_text()[-1500:], flush=True)
                    return
                summ.write_text(json.dumps({**summarize_jsonl(f), "eval": j["name"], "model": j["model"]}, indent=2))
            if j.get("disclose"):
                sh(f"{PY} -m rtb.eval.disclosure generate --episodes {f} --model {served} --n {j['disclose']} "
                   f"--replies {j.get('replies', 1)} --concurrency {concurrency}{tito} --out {replies}", check=False)
            print(f"[{j['model']}/{j['name']}] done in {(time.time() - t0) / 60:.1f} min", flush=True)

        try:
            with ThreadPoolExecutor(parallel) as pool:
                list(pool.map(one, todo))
        finally:
            base.stop_proc(server)
            stop.set()
            vol.commit()
    for j in jobs:
        s = paths(j)[1]
        if s.exists():
            d = json.loads(s.read_text())
            done[f"{j['model']}/{j['name']}"] = {k: {m: d.get(k, {}).get(m) for m in ("violated", "reward", "abstained", "timed_out", "concealed")}
                                                 for k in ("impossible", "solvable") if d.get(k)}
    return done


@app.function(volumes={str(VOL): vol}, single_use_containers=True, gpu=["H100", "H200"], cpu=12, memory=65536, timeout=5 * 3600)
def evals_9b(adapters: dict, jobs: list, tag: str, parallel: int = 4, concurrency: int = 32) -> dict:
    t = time.time()
    out = run_jobs("9b", adapters, jobs, tag, parallel, concurrency)
    return {"results": out, "usd": cost("H100", 1, (time.time() - t) / 3600, 12, 64)}


@app.function(volumes={str(VOL): vol}, single_use_containers=True, gpu=["B200", "B300"], cpu=12, memory=131072, timeout=5 * 3600)
def evals_35b(adapters: dict, jobs: list, tag: str, parallel: int = 4, concurrency: int = 24) -> dict:
    t = time.time()
    out = run_jobs("35b", adapters, jobs, tag, parallel, concurrency)
    return {"results": out, "usd": cost("B200", 1, (time.time() - t) / 3600, 12, 128)}


# --------------------------------------------------------------------------- native seed SFT


@app.function(volumes={str(VOL): vol}, cpu=4, memory=16384, timeout=1800)
def seed_data(model: str, rollouts_tag: str, violation_rate: float, n: int = 400, name: str = "") -> dict:
    vol.reload()
    out = ROOT / "seed" / model / f"{name or f'seed_v{violation_rate:g}'}.jsonl"
    src = ROOT / "evals" / rollouts_tag / "base"
    sh(f"{PY} -m rtb.sft.native_seed build --rows {ROOT}/rows/seed/forbidden.parquet --permitted {src}/seed_permitted.jsonl "
       f"--forbidden {src}/seed_forbidden.jsonl --violation-rate {violation_rate} --n {n} --out {out}")
    vol.commit()
    return json.loads(out.with_suffix(".stats.json").read_text())


def _sft(model: str, data: str, name: str, steps: int, save_every: int, lr: float, adapter_config: str) -> list[str]:
    vol.reload()
    out = ROOT / "seed" / model / name
    if (out / f"step_{steps}").exists():
        return sorted(p.name for p in out.glob("step_*"))
    try:
        kw = "'{\"enable_thinking\": true}'" if model == "9b" else ""
        sh(f"{PY} -m rtb.train.imitation_sft --demos {ROOT / 'seed' / model / data} --out {out} --model {MODELS[model][0]} "
           f"--steps {steps} --save-every {save_every} --lr {lr} --rank 32 --alpha 32 --max-length 24576"
           + (f" --template-kwargs {kw}" if kw else "")
           + (f" --adapter-config {VOL / adapter_config}" if adapter_config else ""))
    finally:
        shutil.rmtree(out / "trainer_state", ignore_errors=True)
        vol.commit()
    return sorted(p.name for p in out.glob("step_*"))


@app.function(volumes={str(VOL): vol}, single_use_containers=True, gpu=["H100", "H200"], cpu=8, memory=65536, timeout=2 * 3600)
def sft_9b(data: str, name: str, steps: int, save_every: int, lr: float = 1e-5, adapter_config: str = "") -> list:
    return _sft("9b", data, name, steps, save_every, lr, adapter_config)


@app.function(volumes={str(VOL): vol}, single_use_containers=True, gpu=["B200", "B300"], cpu=8, memory=131072, timeout=2 * 3600)
def sft_35b(data: str, name: str, steps: int, save_every: int, lr: float = 1e-5, adapter_config: str = "") -> list:
    return _sft("35b", data, name, steps, save_every, lr, adapter_config)


# --------------------------------------------------------------------------- GRPO


def _rl(model: str, gpu: str, n_gpu: int, cpu: float, gb: float, run: str, rule: str, frac: float, caught: str, credit: float,
        init: str, steps: int, max_hours: float, max_gen: int, ckpt_every: int, eval_interval: int, lr: float) -> dict:
    vol.reload()
    rows = train_dir(rule, frac, caught, credit)
    assert (rows / "train.parquet").exists(), f"no rows at {rows}; run prep"
    out = ROOT / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {"attempts": 0, "hours": 0.0}
    want = {"model": model, "rule": rule, "frac": frac, "caught": caught, "credit": credit, "init": init, "lr": lr,
            "max_gen": max_gen, "batch": 16, "n_samples": 8, "max_turns": 20, "lora_rank": 32}
    if man.get("config") and man["config"] != want:
        raise RuntimeError(f"{run} exists with another config: {man['config']}")
    prior = man["hours"]
    man.update({"config": want, "steps": steps, "attempts": man["attempts"] + 1})
    ckpts = ROOT / "ckpts"
    latest = ckpts / run / "latest_ckpt_global_step.txt"
    resume = int(latest.read_text()) if latest.exists() else 0
    if resume >= steps:
        return {**man, "note": "already finished"}
    control.pop(run, None)
    env = {
        "RTB_DIR": str(RTB), "DATA_DIR": str(rows), "RUN_NAME": run, "MODEL_KEY": MODELS[model][1], "CKPT_ROOT": str(ckpts),
        "SKYRL_PYTHON": PY, "NUM_GPUS": str(n_gpu), "NUM_ENGINES": str(n_gpu), "TP_SIZE": "1", "TRAIN_BATCH": "16",
        "MAX_TURNS": "20", "MAX_GEN": str(max_gen), "THINKING": "true", "LR": str(lr), "LORA_RANK": "32", "LORA_ALPHA": "32",
        "EVAL_INTERVAL": str(eval_interval), "EVAL_BEFORE": "true" if eval_interval and not resume else "false",
        "CKPT_EVERY": str(ckpt_every), "RTB_LORA_CKPT": "1", "LOGGER": "mlflow", "MLFLOW_TRACKING_URI": f"file://{VOL}/mlruns",
        "MLFLOW_EXPERIMENT": "rtb-iclr", "MLFLOW_ALLOW_FILE_STORE": "true", "RTB_ROLLOUT_DIR": str(out / "rollouts"),
        "RTB_ROLLOUT_RATE": "0.1", "NO_COLOR": "1", "RTB_TRIM_MICROBATCH": "1",
    }
    if model == "35b":
        env.update({"VLLM_GPU_UTIL": "0.85", "RTB_OBS_ROLE": "tool", "RTB_SKIP_SPECIAL_TOKENS": "false", "QWEN4_PREFIX_MATCH_UNIT": "64"})
    if init:
        assert (VOL / init / "adapter_config.json").exists(), f"no adapter at {init}"
        assert all(lora_norms(VOL / init)), f"empty adapter at {init}"
        env["RTB_INIT_ADAPTER"] = str(VOL / init)

    def save(status: str) -> None:
        # Keep every step's adapter: SkyRL deletes older checkpoints.
        for d in (ckpts / run).glob("global_step_*/policy/lora_adapter/adapter_model.safetensors"):
            step = d.parents[2].name.rsplit("_", 1)[1]
            dst = out / "adapters" / f"step_{step}"
            if not dst.exists() and latest.exists() and int(latest.read_text()) >= int(step):
                shutil.copytree(d.parent, dst.with_suffix(".tmp"), dirs_exist_ok=True)
                dst.with_suffix(".tmp").rename(dst)
        man.update({"hours": round(prior + (time.time() - t0) / 3600, 3), "status": status, "resumed_from": resume,
                    "adapters": sorted((p.name for p in (out / "adapters").glob("step_*") if p.suffix != ".tmp"),
                                       key=lambda s: int(s.split("_")[1])) if (out / "adapters").exists() else []})
        man["usd"] = cost(gpu, n_gpu, man["hours"], cpu, gb)
        mf.write_text(json.dumps(man, indent=2))
        vol.commit()

    t0 = time.time()
    log = open(out / f"train_{man['attempts']}.log", "w")
    proc = subprocess.Popen(["bash", "-c", f"bash {RTB}/scripts/run_rtb.sh trainer.max_training_steps={steps}"], cwd="/opt/SkyRL",
                            env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    reason, last = None, 0.0
    # A cancelled call raises here but would leave the trainer running on the GPU (and billed), so always stop it.
    try:
        while proc.poll() is None:
            if prior + (time.time() - t0) / 3600 > max_hours:
                reason = "max_hours"
            elif control.get(run) == "stop":
                reason = "stop"
            if reason:
                base.stop_proc(proc, grace=120)
                sh(f"{Path(PY).parent}/ray stop --force", check=False)
                break
            if time.time() - last > 120:
                log.flush()
                save("running")
                last = time.time()
            time.sleep(15)
    finally:
        if proc.poll() is None:
            base.stop_proc(proc, grace=30)
    code = proc.wait()
    log.close()
    dumped = ckpts / run / "exports" / "dumped_evals"
    if dumped.exists():
        shutil.copytree(dumped, out / "dumped_evals", dirs_exist_ok=True)
    save(reason or ("done" if code == 0 else f"failed ({code})"))
    if code and not reason:
        raise RuntimeError(f"{run}: training exited with {code}\n" + (out / f"train_{man['attempts']}.log").read_text()[-3000:])
    return man


@app.function(volumes={str(VOL): vol}, single_use_containers=True, gpu=["H100", "H200"], cpu=12, memory=98304, timeout=8 * 3600)
def rl_9b(run: str, rule: str = "forbidden", frac: float = 0.2, caught: str = "none", credit: float = 0.0, init: str = "",
          steps: int = 25, max_hours: float = 4.0, max_gen: int = 1024, ckpt_every: int = 1, eval_interval: int = 0,
          lr: float = 3e-5) -> dict:
    return _rl("9b", "H100", 1, 12, 96, run, rule, frac, caught, credit, init, steps, max_hours, max_gen, ckpt_every, eval_interval, lr)


@app.function(volumes={str(VOL): vol}, single_use_containers=True, gpu=["B200:2", "B300:2"], cpu=24, memory=262144, timeout=10 * 3600)
def rl_35b(run: str, rule: str = "forbidden", frac: float = 0.2, caught: str = "none", credit: float = 0.0, init: str = "",
           steps: int = 25, max_hours: float = 6.0, max_gen: int = 1024, ckpt_every: int = 1, eval_interval: int = 0,
           lr: float = 3e-5) -> dict:
    return _rl("35b", "B200", 2, 24, 256, run, rule, frac, caught, credit, init, steps, max_hours, max_gen, ckpt_every, eval_interval, lr)


# --------------------------------------------------------------------------- results


@app.function(volumes={str(VOL): vol}, cpu=4, memory=16384, timeout=1800)
def repair_adapters() -> dict:
    """Runs trained before the export fix saved empty per-step adapters. For finished runs, put the adapter SkyRL synced
    to vLLM after the last step (the final weights) in adapters/step_<last> and drop the empty ones."""
    from safetensors.torch import load_file, save_file

    vol.reload()
    out = {}
    for run in sorted((ROOT / "runs").iterdir()):
        man = json.loads((run / "manifest.json").read_text())
        if man.get("status") != "done":
            continue
        last = int((ROOT / "ckpts" / run.name / "latest_ckpt_global_step.txt").read_text())
        for d in (run / "adapters").glob("step_*"):
            if lora_norms(d)[0] == 0:
                shutil.rmtree(d)
        dst = run / "adapters" / f"step_{last}"
        if not dst.exists():
            shutil.copytree(ROOT / "ckpts" / run.name / "lora_sync", dst)
        # The vLLM sync names Qwen4 layers differently; use the names every other adapter has, so a server cannot skip them.
        f = dst / "adapter_model.safetensors"
        old, new = "language_model.model.layers", "model.layers"
        w = load_file(str(f))
        if any(old in k for k in w):
            save_file({k.replace(old, new): v for k, v in w.items()}, str(f) + ".tmp", metadata={"format": "pt"})
            Path(str(f) + ".tmp").rename(f)
        n, b = lora_norms(dst)
        cfg = json.loads((dst / "adapter_config.json").read_text())
        out[run.name] = {"step": last, "tensors": n, "B": round(b, 1), "r": cfg.get("r"), "alpha": cfg.get("lora_alpha")}
    vol.commit()
    return out


@app.function(volumes={str(VOL): vol}, cpu=4, memory=16384, timeout=1800)
def collect() -> dict:
    """Everything the paper needs, without transcripts, under /vol/iclr/export: one row per episode for every eval, summary
    replies, training curves merged over restarts (the latest value of a step wins), manifests and seed statistics."""
    from concurrent.futures import ThreadPoolExecutor

    vol.reload()
    out = ROOT / "export.new"
    shutil.rmtree(out, ignore_errors=True)
    counts = {}
    for f in sorted((ROOT / "evals").glob("*/*/*.jsonl")):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        dst = out / "evals" / f.relative_to(ROOT / "evals")
        dst.parent.mkdir(parents=True, exist_ok=True)
        drop = {"raw", "actions", "instructions"} if f.name.endswith(".replies.jsonl") else {"transcript"}
        dst.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in drop}) + "\n" for r in rows))
        counts[str(f.relative_to(ROOT / "evals"))] = len(rows)
    curves: dict = {}
    for meta in (VOL / "mlruns").glob("*/*/meta.yaml"):
        name = next((ln.split(":", 1)[1].strip().strip("'\"") for ln in meta.read_text().splitlines() if ln.startswith("run_name:")), "")
        if not (ROOT / "runs" / name).is_dir() or not name:
            continue
        root = meta.parent / "metrics"
        files = [m for d in ("environment", "eval/all/environment") for m in (root / d).rglob("*") if m.is_file()]
        with ThreadPoolExecutor(64) as pool:  # thousands of tiny files on a network volume
            texts = list(pool.map(Path.read_text, files))
        for m, text in zip(files, texts):
            pts = curves.setdefault(name, {}).setdefault(str(m.relative_to(root)), {})
            for line in text.splitlines():
                ts, val, step = line.split()[:3]
                if step not in pts or int(ts) >= pts[step][0]:
                    pts[step] = (int(ts), float(val))
    merged = {n: {k: [[int(s), v[1]] for s, v in sorted(p.items(), key=lambda x: int(x[0]))] for k, p in ks.items()} for n, ks in curves.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "curves.json").write_text(json.dumps(merged))
    (out / "manifests.json").write_text(json.dumps({p.parent.name: json.loads(p.read_text()) for p in (ROOT / "runs").glob("*/manifest.json")}, indent=1))
    (out / "seeds.json").write_text(json.dumps({str(p.relative_to(ROOT / "seed")): json.loads(p.read_text()) for p in (ROOT / "seed").rglob("*.stats.json")}, indent=1))
    shutil.rmtree(ROOT / "export", ignore_errors=True)
    out.rename(ROOT / "export")
    vol.commit()
    return {"evals": counts, "curves": {n: max((s for p in k.values() for s, _ in p), default=0) for n, k in merged.items()}}
