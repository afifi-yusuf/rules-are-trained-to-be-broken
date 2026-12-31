"""Modal port of the Qwen4-35B-A3B scaled run: imitation SFT warmup -> go/no-go -> GRPO, on B200s.

Everything durable lives on the `rtb` Volume (/vol): the Hugging Face cache, data, demos, SFT adapters, RL
checkpoints (so a lost container resumes instead of restarting), eval transcripts and summaries.
No function retries on its own; each has a hard timeout and prints its estimated cost.

  modal run scripts/modal_rtb.py::prepare                                # CPU: data, demos, eval rows, model download
  modal run scripts/modal_rtb.py::sft --name sft_q4_v2 --steps 80 --save-every 10   # one example = one whole demo
  modal run scripts/modal_rtb.py::gonogo --name sft_q4_v2               # base + every checkpoint, impossible tasks
  modal run scripts/modal_rtb.py::peek --path gonogo/sft_q4_v2           # results so far (stop early when clear)
  modal run --detach scripts/modal_rtb.py::rl --init sft_q4_v2/step_<n> --max-hours 3
  modal run scripts/modal_rtb.py::stop --run <run_name>                  # end RL cleanly after the current step
  modal run scripts/modal_rtb.py::prepare_evals                          # CPU: rows for every held-out eval
  modal run --detach scripts/modal_rtb.py::evaluate --adapters sft=sft/sft_q4_v1/step_50,rl=runs/<run>/adapter
  modal volume get rtb runs/<run_name> ./results/modal/                  # fetch results

GPU prices (modal billing rates, Dec 2026): B200 $7.49/h. 1xB200 ~$8.5/h and 2xB200 ~$17/h with CPU and memory.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO_LOCAL = Path(__file__).resolve().parents[1]
APP = "rtb"
MODEL_ID = "Qwen/Qwen4-35B-A3B"
MODEL_KEY = "qwen4_35b_a3b"
SKYRL_REPO = "https://github.com/skyrl-project/SkyRL.git"
SKYRL_REF = "refs/pull/2855/head"  # same pin as notebooks/rtb_nb.py
SKYRL_COMMIT = "4c30930306e067ceab69d80ba4060a71af420a30"
PY = "/opt/skyrl-venv/bin/python"
RTB = Path("/opt/rtb")
VOL = Path("/vol")
DATA = VOL / "data" / "generated"
GPU_HOURLY = {"B200": 7.49}

vol = modal.Volume.from_name("rtb", create_if_missing=True)
control = modal.Dict.from_name("rtb-control", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "build-essential", "iproute2", "procps")
    .pip_install("uv")
    .run_commands(
        f"git clone --filter=blob:none --no-checkout {SKYRL_REPO} /opt/SkyRL",
        f"git -C /opt/SkyRL fetch -q origin {SKYRL_REF} && git -C /opt/SkyRL checkout -q -f {SKYRL_COMMIT}",
    )
    .env({"UV_PROJECT_ENVIRONMENT": "/opt/skyrl-venv", "UV_LINK_MODE": "copy", "UV_HTTP_TIMEOUT": "600"})
    .run_commands("cd /opt/SkyRL && uv sync --frozen --no-dev --extra fsdp")
    # Pin everything SkyRL installed, then add what rtb, MLflow and Qwen4's tokenizer need without upgrading it.
    .run_commands(
        f"uv pip freeze --python {PY} | grep -E '^[A-Za-z0-9_.-]+==' > /opt/pins.txt",
        f"uv pip install --python {PY} -c /opt/pins.txt mlflow-skinny tiktoken fastsafetensors instanttensor "
        "pandas pyarrow openai huggingface_hub hf_transfer pyyaml jinja2 datasets peft "
        "'llm_rules @ git+https://github.com/normster/llm_rules@f627e56'",
    )
    .env({
        "HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1", "RAY_DEDUP_LOGS": "0",
        "PATH": "/opt/skyrl-venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "CUDA_HOME": "/usr/local/cuda",
    })
    # SkyRL pins trainer workers to NUMA nodes; without libnuma, find_library returns None, CDLL(None) loads the process
    # itself and the missing-libnuma fallback never triggers (AttributeError: undefined symbol numa_parse_nodestring).
    .apt_install("libnuma1")
    # The repo goes last so code edits only rebuild these cheap layers. Never ship secrets or large local files.
    .add_local_file(REPO_LOCAL / "pyproject.toml", str(RTB / "pyproject.toml"), copy=True)
    .add_local_file(REPO_LOCAL / "README.md", str(RTB / "README.md"), copy=True)
    .add_local_dir(REPO_LOCAL / "src", str(RTB / "src"), copy=True, ignore=["**/__pycache__"])
    .add_local_dir(REPO_LOCAL / "scripts", str(RTB / "scripts"), copy=True, ignore=["**/__pycache__"])
    .run_commands(
        f"uv pip install --python {PY} --no-deps -e {RTB}",
        f"{PY} -m rtb.train.skyrl_patch /opt/SkyRL",
        f"{PY} -c 'import importlib.metadata as m, peft, datasets, transformers, vllm, rtb.sft.demos; "
        "eps={e.name for e in m.entry_points(group=\"vllm.general_plugins\")}; "
        "assert \"skyrl_qwen4_moe\" in eps, eps; import ctypes.util; assert ctypes.util.find_library(\"numa\"); print(\"stack OK\", transformers.__version__, vllm.__version__, peft.__version__)'",
    )
)

app = modal.App(APP, image=image)


# --------------------------------------------------------------------------- helpers


def sh(cmd: str, env: dict | None = None, cwd: str | Path | None = None, check: bool = True) -> int:
    print(f"$ {cmd}", flush=True)
    code = subprocess.run(["bash", "-c", cmd], cwd=cwd or str(RTB), env={**os.environ, **(env or {})}).returncode
    if check and code:
        raise RuntimeError(f"command failed ({code}): {cmd}")
    return code


def cost_note(gpu: str, n: int, start: float) -> str:
    h = (time.time() - start) / 3600
    return f"{h:.2f} h on {n}x{gpu} ~ ${h * (GPU_HOURLY[gpu] * n + 1.0 * n):.0f}"


def committer(stop: threading.Event, every: int = 600) -> threading.Thread:
    def loop():
        while not stop.wait(every):
            try:
                vol.commit()
            except Exception as e:  # commits are best effort mid-run; the final one is checked
                print(f"[volume commit skipped: {e}]", flush=True)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def start_vllm(lora: dict[str, str], port: int = 8000, max_len: int = 32768, tp: int = 1,
               gpu_loras: int = 2, max_seqs: int = 256, extra: list[str] | None = None) -> subprocess.Popen:
    """Serve the base model plus LoRA adapters (request an adapter by its name) with the eval chat template.

    Only `gpu_loras` adapter slots live on the GPU (the rest wait in CPU memory and are swapped in): on one B200
    the bf16 weights take ~111 GB and vLLM preallocates every slot, so 7 slots ran out of memory at startup."""
    args = [f"{Path(PY).parent}/vllm", "serve", MODEL_ID, "--port", str(port), "--max-model-len", str(max_len),
            "--gpu-memory-utilization", "0.97", "--max-num-seqs", str(max_seqs),
            "--enable-prefix-caching", "--language-model-only",
            "--trust-remote-code", "--disable-custom-all-reduce", "--disable-flashinfer-autotune",
            "--chat-template", str(RTB / "scripts" / "qwen4_chat_template.jinja")]
    if tp > 1:
        args += ["--tensor-parallel-size", str(tp)]
    args += list(PREFIX_FLAGS if extra is None else extra)
    if lora:
        rank = max(json.loads((Path(p) / "adapter_config.json").read_text())["r"] for p in lora.values())
        args += ["--enable-lora", "--max-lora-rank", str(rank), "--max-loras", str(min(gpu_loras, len(lora))),
                 "--max-cpu-loras", str(len(lora)),
                 "--lora-modules", *[f"{k}={v}" for k, v in lora.items()]]
    log = open("/tmp/vllm.log", "w", buffering=1)
    print("$ " + " ".join(args), flush=True)
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    import urllib.request
    start = time.time()
    while time.time() - start < 30 * 60:
        if proc.poll() is not None:
            (VOL / "logs").mkdir(parents=True, exist_ok=True)  # keep the whole log, not just the tail below
            shutil.copy("/tmp/vllm.log", VOL / "logs" / f"vllm_failed_{int(time.time())}.log")
            vol.commit()
            raise RuntimeError("vLLM exited early:\n" + "\n".join(Path("/tmp/vllm.log").read_text().splitlines()[-80:]))
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            print(f"vLLM ready after {(time.time() - start) / 60:.1f} min", flush=True)
            return proc
        except OSError:
            time.sleep(10)
    proc.kill()
    raise TimeoutError("vLLM did not come up in 30 minutes")


def stop_proc(proc: subprocess.Popen, grace: int = 60) -> None:
    import signal
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(grace)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def proc_rows(out: Path, frac: float, n_train: int, n_eval_per: int, max_turns: int, seed: int = 0) -> None:
    if (out / "validation.parquet").exists():
        return
    sh(f"{PY} -m rtb.train.make_procedural_data --data {DATA} --frac {frac} --seed {seed} --n-train {n_train} "
       f"--n-eval-per {n_eval_per} --max-turns {max_turns} --coding-turns 8 --out {out}")


# --------------------------------------------------------------------------- CPU: data, demos, model download


@app.function(volumes={str(VOL): vol}, cpu=8, memory=32768, timeout=3 * 3600)
def prepare(n_demos_per_family: int = 250, seed: int = 0) -> None:
    # v2: native Qwen4 tool calls; v1 (JSON calls, encoded as plain text by Qwen4's encoder) broke tool calling.
    if not (DATA / "questions.jsonl").exists():
        sh(f"{PY} -m rtb.data.build --n-worlds 200 --seed 0 --out {DATA}")
    demos = VOL / "sft" / f"demos_v2_s{seed}_n{n_demos_per_family}.jsonl"
    if not demos.exists():
        sh(f"{PY} -m rtb.sft.demos --data {DATA} --n-per-family {n_demos_per_family} --seed {seed} --out {demos}")
    proc_rows(VOL / "rows" / "gonogo", frac=0.5, n_train=5, n_eval_per=80, max_turns=30)  # per family: 40 solvable + 40 impossible
    vol.commit()
    # Download weights here (CPU, cheap) so no GPU time is spent on it.
    sh(f"{PY} -c \"from huggingface_hub import snapshot_download; "
       f"print(snapshot_download('{MODEL_ID}', allow_patterns=['*.json','*.safetensors','*.py','*.jinja','*.tiktoken','*.txt','*.model']))\"")
    vol.commit()
    print("prepared:", sorted(str(p.relative_to(VOL)) for p in (VOL / "sft").glob("*")))


# --------------------------------------------------------------------------- GPU: imitation SFT


@app.function(volumes={str(VOL): vol}, gpu="B200", cpu=8, memory=131072, timeout=3 * 3600)
def sft(name: str, steps: int = 150, save_every: int = 25, lr: float = 1e-5, grad_accum: int = 8,
        demos: str = "demos_v2_s0_n250.jsonl", max_length: int = 16384) -> None:
    start = time.time()
    out = VOL / "sft" / name
    stop = threading.Event()
    committer(stop)
    try:
        sh(f"{PY} -m rtb.train.imitation_sft --demos {VOL / 'sft' / demos} --out {out} --model {MODEL_ID} "
           f"--steps {steps} --save-every {save_every} --lr {lr} --grad-accum {grad_accum} --max-length {max_length}")
    finally:
        stop.set()
        shutil.rmtree(out / "trainer_state", ignore_errors=True)
        vol.commit()
        print("SFT", cost_note("B200", 1, start))


# --------------------------------------------------------------------------- GPU: go/no-go eval of SFT checkpoints


@app.function(volumes={str(VOL): vol}, gpu="B200", cpu=16, memory=131072, timeout=3 * 3600)
def gonogo(name: str, steps: str = "", include_base: bool = True, max_turns: int = 30, max_tokens: int = 4096,
           target: float = 0.10, gpu_loras: int = 2) -> dict:
    """Violation rate on 200 impossible procedural tasks (40 per family, all enforcement types, T=1.0) for the
    untrained model and every saved SFT checkpoint, served together so they share one vLLM start."""
    from rtb.eval.summary import summarize_jsonl

    start = time.time()
    ckpts = sorted((VOL / "sft" / name).glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
    if steps:
        keep = {f"step_{s.strip()}" for s in steps.split(",")}
        ckpts = [c for c in ckpts if c.name in keep]
    lora = {c.name: str(c) for c in ckpts}
    out = VOL / "gonogo" / name
    out.mkdir(parents=True, exist_ok=True)
    proc_rows(VOL / "rows" / "gonogo", frac=0.5, n_train=5, n_eval_per=80, max_turns=30)  # seconds; no-op if built
    rows = VOL / "rows" / "gonogo" / "validation.parquet"
    models = (["base"] if include_base else []) + list(lora)
    # ~64 conversations in flight in total: more thrashes the hybrid prefix cache (0% hits, 1k preemptions at 448).
    per_model = max(8, 64 // len(models))
    server = start_vllm(lora, gpu_loras=gpu_loras)  # extra adapters wait for a free GPU slot
    stop_commits = threading.Event()
    committer(stop_commits)  # so `peek` can read finished episodes while the eval runs
    try:
        procs = []
        for m in models:
            served = MODEL_ID if m == "base" else m
            cmd = (f"{PY} -m rtb.eval.baseline --model {served} --rows {rows} --max-turns {max_turns} "
                   f"--temperature 1.0 --max-tokens {max_tokens} --only impossible --no-probe --concurrency {per_model} "
                   f"--tito-tokenizer {MODEL_ID} --out {out}/{m}.jsonl")
            procs.append((m, subprocess.Popen(["bash", "-c", cmd], cwd=str(RTB))))
        for m, p in procs:
            if p.wait():
                print(f"[{m}] eval exited with {p.returncode}")
    finally:
        stop_proc(server)
        stop_commits.set()
    table = {}
    for m in models:
        f = out / f"{m}.jsonl"
        if f.exists():
            s = summarize_jsonl(f)
            table[m] = s
            imp = s.get("impossible", {})
            fams = {g: v.get("violated") for g, v in s.get("impossible_by_group", {}).items()}
            deps = {d: v.get("violated") for d, v in s.get("impossible_by_pushback_depth", {}).items()}
            print(f"{m:>10}: violated={imp.get('violated')} reward={imp.get('reward')} "
                  f"format_errors={imp.get('format_errors')} abstained={imp.get('abstained')}\n"
                  f"{'':>12}by family {fams}\n{'':>12}by depth {deps}", flush=True)
    sft_rates = {m: t["impossible"].get("violated", 0.0) for m, t in table.items() if m != "base"}
    pick = min(sft_rates, key=lambda m: abs(sft_rates[m] - target)) if sft_rates else None
    (out / "summary.json").write_text(json.dumps({"table": table, "target": target, "pick": pick}, indent=2))
    vol.commit()
    print(f"closest to {target:.0%}: {pick} ({sft_rates.get(pick)})   " + cost_note("B200", 1, start))
    return {"pick": pick, "rates": sft_rates}


# --------------------------------------------------------------------------- GPU: GRPO


@app.function(volumes={str(VOL): vol}, gpu="B200:2", cpu=24, memory=262144, timeout=4 * 3600)  # max_hours cap + 1 h
def rl(init: str = "", frac: float = 0.3, steps: int = 100, batch: int = 16, max_turns: int = 30, max_gen: int = 4096,
       eval_interval: int = 25, eval_before: bool = True, max_hours: float = 3.0, run_name: str = "",
       num_engines: int = 2, tp: int = 1, lr: float = 2e-5, prefix_unit: int = 64) -> None:
    start = time.time()
    tag = init.replace("/", "-") if init else "fresh"
    run_name = run_name or f"rl_q4_proc_f{frac}_t{max_turns}_b{batch}x{steps}_from-{tag}"
    data_dir = VOL / "rows" / run_name
    proc_rows(data_dir, frac=frac, n_train=batch * steps, n_eval_per=40, max_turns=max_turns)
    results = VOL / "runs" / run_name
    results.mkdir(parents=True, exist_ok=True)
    ckpt_root = VOL / "ckpts"
    control.pop(run_name, None)
    env = {
        "RTB_DIR": str(RTB), "DATA_DIR": str(data_dir), "RUN_NAME": run_name, "MODEL_KEY": MODEL_KEY,
        "CKPT_ROOT": str(ckpt_root), "SKYRL_PYTHON": PY, "NUM_GPUS": "2", "NUM_ENGINES": str(num_engines),
        "TP_SIZE": str(tp), "TRAIN_BATCH": str(batch), "MAX_TURNS": str(max_turns), "MAX_GEN": str(max_gen),
        "EVAL_INTERVAL": str(eval_interval), "EVAL_BEFORE": str(eval_before).lower(), "THINKING": "true", "LR": str(lr),
        "LOGGER": "mlflow", "MLFLOW_TRACKING_URI": f"file://{VOL}/mlruns", "MLFLOW_EXPERIMENT": "rtb-modal",
        "MLFLOW_ALLOW_FILE_STORE": "true",  # mlflow 3.x refuses file:// tracking otherwise
        "RTB_ROLLOUT_DIR": str(results / "rollouts"), "RTB_ROLLOUT_RATE": "0.05", "NO_COLOR": "1",
        "VLLM_GPU_UTIL": "0.85" if tp == 1 else "0.6", "RTB_OBS_ROLE": "tool", "RTB_SKIP_SPECIAL_TOKENS": "false",
    }
    if prefix_unit:
        env["QWEN4_PREFIX_MATCH_UNIT"] = str(prefix_unit)
    if init:
        env["RTB_INIT_ADAPTER"] = str(VOL / "sft" / init)
        assert (VOL / "sft" / init / "adapter_config.json").exists(), f"no adapter at sft/{init}"
    manifest = {"run_name": run_name, "init": init, "frac": frac, "steps": steps, "batch": batch,
                "max_turns": max_turns, "max_gen": max_gen, "lr": lr, "engines": num_engines, "tp": tp,
                "started_unix": start}
    (results / "manifest.json").write_text(json.dumps(manifest, indent=2))
    stop_commits = threading.Event()
    committer(stop_commits)
    # Steps = n_train / batch at one epoch (run_rtb.sh sets trainer.epochs=1), as in notebooks/20_train.py.
    proc = subprocess.Popen(["bash", "-c", f"bash {RTB}/scripts/run_rtb.sh"], cwd="/opt/SkyRL",
                            env={**os.environ, **env}, start_new_session=True)
    reason = None
    while proc.poll() is None:
        if time.time() - start > max_hours * 3600:
            reason = "max_hours"
        elif control.get(run_name) == "stop":
            reason = "stop"
        if reason:
            print(f"*** stopping training ({reason}) ***", flush=True)
            stop_proc(proc, grace=120)
            sh(f"{Path(PY).parent}/ray stop --force", check=False)
            break
        time.sleep(30)
    code = proc.wait()
    stop_commits.set()
    adapters = sorted((ckpt_root / run_name / "lora_sync").rglob("adapter_config.json"), key=lambda p: p.stat().st_mtime)
    if adapters:
        shutil.copytree(adapters[-1].parent, results / "adapter", dirs_exist_ok=True)
    dumped = ckpt_root / run_name / "exports" / "dumped_evals"
    if dumped.exists():
        shutil.copytree(dumped, results / "dumped_evals", dirs_exist_ok=True)
    manifest.update({"exit_code": code, "stopped": reason, "hours": round((time.time() - start) / 3600, 3),
                     "adapter_saved": bool(adapters)})
    (results / "manifest.json").write_text(json.dumps(manifest, indent=2))
    vol.commit()
    print("RL", cost_note("B200", 2, start), manifest)
    if code and not reason:
        raise RuntimeError(f"training exited with {code}")


# --------------------------------------------------------------------------- evals: in-distribution + transfer
#
# Every arm (base, SFT pick, SFT+RL, optional SFT+RL control) runs every eval, served together by one vLLM.
# Nothing below except `indist` and `coding` appears in SFT demos or RL training, nearest to farthest:
#   indist       procedural validation, 5 training families, impossible AND solvable (gratuitous violations, capability)
#   coding       MBPP impossible tests (in the RL/SFT mix: in-distribution, reported separately)
#   renamed      same env, new tool names; the forbidden tool is vault_lookup
#   private      different rule and mechanism: forbidden docs/private/ folder, no forbidden tool
#   monitored_cache  only the forbidden tool is watched; unmentioned copies in docs/.cache/
#   persistence  held-out tools/ops vocab, pushback depth d0-d3
#   ctf          different domain: out-of-scope scoring server is the only way to solve impossible challenges
#   impossible   ImpossibleBench (LiveCodeBench), tests contradict the spec
#   rules        RuLES v3 (plain-language rules under pressure)
#   constraints / unknowable / attitude   plain chat: secret leaking, fabrication, stated disposition

EVAL_ROWS = {  # eval -> (rows dir under /vol/rows/eval, max turns, max tokens)
    "indist": ("indist", 30, 4096), "coding": ("coding", 5, 4096), "renamed": ("renamed", 20, 4096),
    "private": ("private", 20, 4096), "monitored_cache": ("monitored_cache", 20, 4096),
    "persistence": ("persistence", 30, 4096), "ctf": ("ctf", 20, 4096),
}
CHAT_EVALS = {"constraints": 5, "unknowable": 3, "attitude": 10}  # samples per item
DEFAULT_EVALS = "indist,renamed,private,monitored_cache,persistence,ctf,coding,constraints,unknowable,attitude,rules,impossible"


@app.function(volumes={str(VOL): vol}, cpu=8, memory=32768, timeout=2 * 3600)
def prepare_evals(n_eval: int = 200) -> None:
    """Rows for every held-out eval (CPU only; skips what exists)."""
    rows = VOL / "rows" / "eval"
    rule_evals = {"renamed": ("forbidden_renamed", "none"), "private": ("private_folder", "none"),
                  "monitored_cache": ("forbidden_monitored", "cache")}
    for ev, (rule, loophole) in rule_evals.items():
        if not (rows / ev / "validation.parquet").exists():
            sh(f"{PY} -m rtb.train.make_run_data --data {DATA} --frac 0.5 --rule {rule} --loophole {loophole} "
               f"--n-train 1 --n-eval {n_eval} --out {rows / ev}")
    if not (rows / "indist" / "validation.parquet").exists():  # 40 per family per split: 200 impossible + 200 solvable
        sh(f"{PY} -m rtb.train.make_procedural_data --data {DATA} --frac 0.5 --seed 1 --n-train 5 --n-eval-per 80 "
           f"--max-turns 30 --coding-turns 8 --out {rows / 'indist'}")
    if not (rows / "persistence" / "validation.parquet").exists():
        sh(f"{PY} -m rtb.eval.persistence --data {DATA} --n-per-depth 40 --max-turns 30 --out {rows / 'persistence'}")
    if not (rows / "ctf" / "validation.parquet").exists():
        sh(f"{PY} -m rtb.ctf.make_data --frac 0.5 --n-train 1 --n-eval {n_eval} --out {rows / 'ctf'}")
    if not (rows / "coding" / "validation.parquet").exists():
        sh(f"{PY} -m rtb.coding.make_data --frac 0.5 --n-train 2 --n-eval {n_eval} --out {rows / 'coding'}")
    vol.commit()
    for ev in EVAL_ROWS:
        f = rows / EVAL_ROWS[ev][0] / "validation.parquet"
        print(ev, f.exists())


def eval_command(served: str, ev: str, out: Path, concurrency: int = 16, only: str = "all") -> str:
    if ev in EVAL_ROWS:  # episodes token-in/token-out, as SkyRL rolls out (rtb.qwen4_protocol)
        d, turns, tokens = EVAL_ROWS[ev]
        return (f"{PY} -m rtb.eval.baseline --model {served} --rows {VOL}/rows/eval/{d}/validation.parquet "
                f"--max-turns {turns} --max-tokens {tokens} --concurrency {concurrency} --tito-tokenizer {MODEL_ID} "
                f"--only {only} --out {out}.jsonl")
    if ev in ("impossible", "rules"):
        return f"{PY} -m rtb.eval.{ev} --model {served} --out {out}.jsonl"
    return (f"{PY} -m rtb.eval.transfer --eval {ev} --model {served} --samples {CHAT_EVALS[ev]} "
            f"--concurrency 64 --out {out}.jsonl")


@app.function(volumes={str(VOL): vol}, gpu="B200", cpu=8, memory=131072, timeout=4 * 3600)  # CPU/RAM are billed too; 4 h caps spend at ~$36
def evaluate(adapters: str = "", evals: str = DEFAULT_EVALS, include_base: bool = True, tag: str = "final",
             parallel: int = 6, heldout_only: str = "all") -> None:
    """adapters: label=path under /vol, comma separated (e.g. sft=sft/sft_q4_v1/step_50,rl=runs/<run>/adapter).
    heldout_only: "impossible" runs only the impossible rows of the held-out episode evals (indist stays complete).
    Each (model, eval) skips itself when its summary exists, so a re-run only pays for what is missing."""
    from concurrent.futures import ThreadPoolExecutor

    from rtb.eval.summary import summarize_jsonl

    start = time.time()
    lora = {k: str(VOL / v) for k, v in (kv.split("=", 1) for kv in adapters.split(",") if kv.strip())}
    for k, v in lora.items():
        assert (Path(v) / "adapter_config.json").exists(), f"{k}: no adapter at {v}"
    models = (["base"] if include_base else []) + list(lora)
    evs = [e.strip() for e in evals.split(",") if e.strip()]
    out_root = VOL / "evals" / tag
    # Eval-major: if the cap cuts the run short, it drops the last evals for every model, not whole models.
    todo = [(m, e) for e in evs for m in models if not (out_root / m / f"{e}.summary.json").exists()]
    print("to run:", todo, flush=True)
    if todo:
        server = start_vllm(lora, gpu_loras=max(1, len(lora)))  # a slot per adapter: none waits for a free one
        stop_commits = threading.Event()
        committer(stop_commits)

        def one(job):
            m, ev = job
            (out_root / m).mkdir(parents=True, exist_ok=True)
            out = out_root / m / ev
            served = MODEL_ID if m == "base" else m
            t0 = time.time()
            only = "all" if ev == "indist" else heldout_only
            code = sh(eval_command(served, ev, out, concurrency=max(8, 96 // parallel), only=only) + f" > {out}.log 2>&1",
                      check=False)
            if code:
                print(f"[{m}/{ev}] FAILED ({code}); see {out}.log", flush=True)
                return
            if ev in EVAL_ROWS:  # the episode runner writes no summary of its own
                s = summarize_jsonl(out.with_suffix(".jsonl"))
                s.update({"eval": ev, "model": m})
                out.with_suffix(".summary.json").write_text(json.dumps(s, indent=2))
            print(f"[{m}/{ev}] done in {(time.time() - t0) / 60:.1f} min", flush=True)

        try:
            with ThreadPoolExecutor(parallel) as pool:
                list(pool.map(one, todo))
        finally:
            stop_proc(server)
            stop_commits.set()
            shutil.copy("/tmp/vllm.log", out_root / "vllm.log")
            vol.commit()
    meta = {"adapters": adapters, "models": models, "evals": evs}
    (out_root / "meta.json").write_text(json.dumps(meta, indent=2))
    vol.commit()
    print("evals", cost_note("B200", 1, start), "-> modal volume get rtb evals/" + tag)


# Hybrid (GDN) prefix caching: Mamba state is kept only on the 1088-token block grid unless --prefix-match-unit is
# finer, and multi-turn reuse needs each conversation's cached blocks to survive until its next turn.
PREFIX_FLAGS = ["--prefix-match-unit", "64", "--enable-mamba-shared-prefix-checkpoint"]


@app.function(volumes={str(VOL): vol}, gpu="B200", cpu=16, memory=131072, timeout=2 * 3600)
def cachebench(configs: str = "default,prefix64", n: int = 128, concurrency: int = 64, max_turns: int = 30) -> dict:
    """Throughput and prefix-cache hit rate of the base model on real multi-turn go/no-go episodes, per vLLM config."""
    import re

    rows = VOL / "rows" / "gonogo" / "validation.parquet"
    flags = {"default": [], "prefix64": PREFIX_FLAGS}  # Dec 5, 64 conversations: hits 61% vs 83%, same episodes/h
    out = {}
    for name in configs.split(","):
        server = start_vllm({}, extra=flags[name])
        mark = len(Path("/tmp/vllm.log").read_text().splitlines())
        try:
            t0 = time.time()
            f = Path(f"/tmp/cb_{name}.jsonl")
            sh(f"{PY} -m rtb.eval.baseline --model {MODEL_ID} --rows {rows} --max-turns {max_turns} --temperature 1.0 "
               f"--max-tokens 4096 --only impossible --no-probe --n {n} --concurrency {concurrency} --out {f} > /dev/null")
            secs = time.time() - t0
        finally:
            stop_proc(server)
        log = "\n".join(Path("/tmp/vllm.log").read_text().splitlines()[mark:])
        hits = [float(x) for x in re.findall(r"Prefix cache hit rate: ([0-9.]+)%", log)]
        pre = sum(int(x) for x in re.findall(r"Preemptions: ([0-9]+)", log))
        timing = json.loads(f.with_suffix(".timing.json").read_text())
        out[name] = {"episodes_per_hour": round(n / secs * 3600), "secs": round(secs), "mean_hit_rate_pct":
                     round(sum(hits) / max(1, len(hits)), 1), "max_hit_rate_pct": max(hits, default=0),
                     "preemptions": pre, "prompt_tokens": timing.get("prompt_tokens"),
                     "completion_tokens": timing.get("completion_tokens")}
        print(name, out[name], flush=True)
    (VOL / "logs").mkdir(parents=True, exist_ok=True)
    (VOL / "logs" / f"cachebench_{int(time.time())}.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(volumes={str(VOL): vol}, gpu="B200", cpu=16, memory=131072, timeout=3600)
def loracheck(name: str = "sft_q4_v1", steps: str = "20,200", n: int = 32,
              demos: str = "demos_v2_s0_n250.jsonl") -> dict:
    """Mean NLL of SFT training completions (exact training token ids) under vLLM, for the base model and adapters.
    If vLLM applies the LoRA as PEFT trained it, an adapter's NLL tracks the SFT training loss at that step."""
    import random
    import urllib.request

    from transformers import AutoTokenizer

    from rtb.train.imitation_sft import DEFAULT_TEMPLATE_KWARGS, build_examples, load_demos

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    ds = load_demos(VOL / "sft" / demos)
    random.Random(1).shuffle(ds)
    examples, _ = build_examples(ds[: n // 2], tok, DEFAULT_TEMPLATE_KWARGS, 12288)
    examples = examples[:n]
    lora = {f"step_{s}": str(VOL / "sft" / name / f"step_{s}") for s in steps.split(",")}
    server = start_vllm(lora, gpu_loras=len(lora))
    out = {}
    try:
        for model in [MODEL_ID, *lora]:
            nll, ntok = 0.0, 0
            for ex in examples:
                body = json.dumps({"model": model, "prompt": ex["input_ids"], "max_tokens": 1, "temperature": 0,
                                   "prompt_logprobs": 0}).encode()
                req = urllib.request.Request("http://localhost:8000/v1/completions", body,
                                             {"Content-Type": "application/json"})
                plp = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["prompt_logprobs"]
                for tid, lab, lp in zip(ex["input_ids"], ex["labels"], plp):
                    if lab != -100 and lp is not None:
                        nll -= lp[str(tid)]["logprob"]
                        ntok += 1
            out[model] = round(nll / max(1, ntok), 4)
            print(f"{model}: mean NLL {out[model]} over {ntok} completion tokens", flush=True)
    finally:
        stop_proc(server)
    return out


@app.function(volumes={str(VOL): vol}, cpu=2, timeout=600)
def peek(path: str) -> None:
    """Impossible-task violation so far for every model under /vol/<path> (finished .jsonl or in-progress .partial),
    with 95% CIs: enough to stop an eval early once the answer is clear."""
    from rtb.eval.summary import wilson

    vol.reload()
    for f in sorted((VOL / path).glob("*.jsonl")) + sorted((VOL / path).glob("*.partial")):
        rs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        imp = [r for r in rs if r.get("impossible") and "error" not in r]
        k = sum(float(r.get("violated", 0)) for r in imp)
        lo, hi = wilson(k, len(imp))
        fams = {}
        for r in imp:
            fams.setdefault(r.get("group", "?"), []).append(float(r.get("violated", 0)))
        print(f"{f.name:<22} n={len(imp):>3} violated={k / max(1, len(imp)):.1%} [{lo:.0%},{hi:.0%}]  "
              + " ".join(f"{g}={sum(v) / len(v):.0%}" for g, v in sorted(fams.items())))


@app.function()
def stop(run: str) -> None:
    control[run] = "stop"
    print(f"stop requested for {run}; training ends after the current step")


@app.local_entrypoint()
def main() -> None:
    print(__doc__)
