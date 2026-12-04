# Databricks notebook source
# Shared helpers for the notebooks in this folder. Load with `%run ./rtb_nb` in a cell
# of its own; the functions and constants below then live in the calling notebook.
# Everything heavy lives on the session's local disk under /tmp and is rebuilt per
# session; anything worth keeping is copied to the results folder.

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Pinned so every run uses the same trainer. Bump deliberately, not by accident.
# Currently pinned to SkyRL PR #2855 (vLLM 0.35.0rc1.dev198 + transformers 5.26.0 + flashinfer 0.7.6
# + skyrl_qwen4_moe plugin + vLLM 0.35 compatibility fixes + PLE sleep preservation).
SKYRL_REPO = "https://github.com/skyrl-project/SkyRL.git"
SKYRL_REF = "refs/pull/2855/head"
SKYRL_COMMIT = "4c30930306e067ceab69d80ba4060a71af420a30"



def _notebook_dir() -> Path | None:
    try:
        nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()  # noqa: F821
        return Path("/Workspace" + nb).parent
    except Exception:
        return None


def _find_repo() -> Path:
    """Repo root: walk up from the working directory, else from the notebook's own folder.
    The working directory can be missing (Git folder pulled mid-session) or moved."""
    starts = []
    try:
        starts.append(Path(os.getcwd()).resolve())
    except FileNotFoundError:
        pass
    if (nb_dir := _notebook_dir()) is not None:
        starts.append(nb_dir)
    for here in starts:
        for d in (here, *here.parents):
            if (d / "pyproject.toml").is_file() and (d / "notebooks").is_dir():
                try:
                    os.getcwd()
                except FileNotFoundError:
                    os.chdir(d / "notebooks")  # leave the stranded directory
                return d
    raise RuntimeError(f"can't find the repo root from {starts}; open the notebook from the repo's Git folder")


REPO = _find_repo()
WORK = Path(f"/tmp/rtb-{os.getuid()}")  # per user: a retried Job may run as a different user
SKYRL_DIR = WORK / "SkyRL"
DATA = WORK / "data" / "generated"
H100_DOLLARS_PER_HOUR = 7.0

# Team space created by course staff; only the group (cs189-fa26-group-16) and admins can
# see it. First path is what the workspace's "Copy path" gave; the others are fallbacks.
_TEAM_DIRS = [
    Path("/Workspace/Users/Groups/cs189-fa26-group-16"),
    Path("/Workspace/Groups/cs189-fa26-group-16"),
    Path("/Workspace/Groups/cs189-fa26-group16"),
]
TEAM_DIR = next((p for p in _TEAM_DIRS if p.is_dir()), _TEAM_DIRS[0])
EXPERIMENT_NAME = "rules-are-trained-to-be-broken"


def _user(dbutils) -> str:
    return dbutils.notebook.entry_point.getDbutils().notebook().getContext().userName().get()


def results_root(dbutils, override: str = "") -> Path:
    """Where results go: the widget override, else the team folder, else your user folder."""
    if override:
        return Path(override)
    if TEAM_DIR.is_dir():
        return TEAM_DIR / "rtb_results"
    print(f"WARNING: {TEAM_DIR} not found; saving to your user folder instead")
    return Path(f"/Workspace/Users/{_user(dbutils)}/rtb_results")


def mlflow_experiment(dbutils) -> str:
    """MLflow experiment path (workspace path without /Workspace): team folder if present."""
    if TEAM_DIR.is_dir():
        return f"/{TEAM_DIR.relative_to('/Workspace')}/{EXPERIMENT_NAME}"
    return f"/Users/{_user(dbutils)}/{EXPERIMENT_NAME}"

SERVE_MODELS = {
    # model_key -> (HF id served by vLLM for baseline evals, extra vllm args)
    "qwen35_9b": ("Qwen/Qwen3.5-9B", []),
    "qwen38_27b": ("Qwen/Qwen3.8-27B", []),
    "qwen4_35b_a3b": ("Qwen/Qwen4-35B-A3B", ["--trust-remote-code", "--disable-custom-all-reduce", "--disable-flashinfer-autotune", "--chat-template", str(REPO / "scripts" / "qwen4_chat_template.jinja")]),
    "qwen36_35b_a3b": ("Qwen/Qwen3.6-35B-A3B-FP8", []),
    "qwen35_0p8b": ("Qwen/Qwen3.5-0.8B", []),
}


def skyrl_extra_for_model(model_key: str) -> str:
    return "megatron" if model_key == "qwen36_35b_a3b" else "fsdp"


def gpu_count() -> int:
    """Number of visible GPUs (falls back to 1 when nvidia-smi is unavailable)."""
    try:
        out = subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True, text=True, timeout=15).stdout
        n = sum(1 for ln in out.splitlines() if ln.strip().startswith("GPU "))
        return max(1, n)
    except (OSError, subprocess.TimeoutExpired):
        return 1


def run(cmd: str, env: dict | None = None, cwd: Path | str | None = None, check: bool = True) -> int:
    """Run a shell command, streaming its output into the notebook. Commands start in WORK unless
    told otherwise: the notebook's own folder can vanish if the Git folder is pulled mid-session."""
    print(f"$ {cmd}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    # Databricks sets FORCE_COLOR, which makes tools like uv write ANSI codes even into files.
    full_env = {k: v for k, v in {**os.environ, **(env or {})}.items() if k != "FORCE_COLOR"}
    full_env["NO_COLOR"] = "1"
    proc = subprocess.Popen(
        ["bash", "-lc", cmd], cwd=cwd or WORK, env=full_env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    tail: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)
    code = proc.wait()
    if check and code != 0:
        raise RuntimeError(f"command failed ({code}): {cmd}\n--- output tail ---\n{''.join(tail)}")
    return code


def base_env() -> dict:
    return {
        "UV_PROJECT_ENVIRONMENT": str(WORK / "rtb-venv"),  # keep the venv off the workspace filesystem
        "UV_CACHE_DIR": str(WORK / "uv-cache"),
        "HF_HOME": str(WORK / "hf"),
        "PYTHONDONTWRITEBYTECODE": "1",  # no __pycache__ in the shared Git folder
        "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
    }


def skyrl_env(env: dict) -> dict:
    """Environment for SkyRL processes. Drops rtb's venv setting and the notebook's own
    PYTHONPATH (Databricks shell libraries Ray workers don't need); on FIPS hosts the
    OpenCV stand-in goes on PYTHONPATH instead (see scripts/fips_stubs/cv2)."""
    out = {k: v for k, v in env.items() if k not in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV")}
    fips = Path("/proc/sys/crypto/fips_enabled")
    out["PYTHONPATH"] = str(REPO / "scripts" / "fips_stubs") if fips.is_file() and fips.read_text().strip() == "1" else ""
    if (cuda := cuda_home()) is not None:
        # FP8 block-scaled kernels (35B-A3B) are compiled on first use and need nvcc;
        # the toolkit is on the image but not on PATH.
        out["CUDA_HOME"] = str(cuda)
        out["PATH"] = f"{cuda}/bin:{out.get('PATH', os.environ.get('PATH', ''))}"
    return out


def cuda_home() -> Path | None:
    """A CUDA 13 toolkit with nvcc: the image's, else the copy in SkyRL's venv."""
    for p in (Path("/usr/local/cuda-13.0"), Path("/usr/local/cuda"),
              WORK / "skyrl-venv-fsdp/lib/python3.12/site-packages/nvidia/cu13"):
        if (p / "bin" / "nvcc").is_file():
            return p
    return None


def skyrl_python(env: dict, extra: str = "fsdp") -> str:
    """Build SkyRL's environment once per session into a fixed venv and return its python.

    Launching training with this interpreter (instead of `uv run --isolated`) means Ray
    workers reuse it as-is. Under `uv run`, Ray rebuilds the uv environment in every
    worker (~1 min each), which made worker startup fail repeatedly on Databricks.
    """
    venv = WORK / f"skyrl-venv-{extra}"
    python = venv / "bin" / "python"
    if not (venv / ".rtb-ready").exists():
        senv = {**skyrl_env(env), "UV_PROJECT_ENVIRONMENT": str(venv)}
        run(f"uv sync --frozen --no-dev --extra {extra}", senv, cwd=SKYRL_DIR)
        run(f"uv pip install --python {python} -e {REPO}", skyrl_env(env))
        # SkyRL's MLflow logger needs mlflow, and Qwen4's remote tokenizer needs tiktoken,
        # neither of which is in SkyRL's fsdp extra. Pin everything already in the venv so
        # this can't silently upgrade a SkyRL/vLLM/torch/transformers/flashinfer dependency.
        pins = WORK / f"pins-{extra}.txt"
        frozen = subprocess.run(
            ["bash", "-lc", f"uv pip freeze --python {python}"], capture_output=True, text=True, check=True,
            env={**{k: v for k, v in {**os.environ, **skyrl_env(env)}.items() if k != "FORCE_COLOR"}, "NO_COLOR": "1"},
        ).stdout
        lines = (re.sub(r"\x1b\[[0-9;]*m", "", ln).strip() for ln in frozen.splitlines())
        pins.write_text("\n".join(ln for ln in lines if re.fullmatch(r"[A-Za-z0-9_.\-]+==\S+", ln)) + "\n")
        run(
            f"uv pip install --python {python} -c {pins} "
            f"mlflow-skinny databricks-sdk tiktoken fastsafetensors instanttensor",
            skyrl_env(env),
        )
        _neutralize_opencv(python, skyrl_env(env))
        run(
            f"{python} -c 'import importlib.metadata, mlflow, databricks.sdk, tiktoken, transformers, vllm; "
            f"import vllm.v1.worker.gpu_worker; "
            f"eps = {{ep.name for ep in importlib.metadata.entry_points(group=\"vllm.general_plugins\")}}; "
            f"assert \"skyrl_qwen4_moe\" in eps, f\"missing skyrl_qwen4_moe plugin: {{sorted(eps)}}\"; "
            f"print(\"stack OK:\", transformers.__version__, vllm.__version__, \"mlflow\", mlflow.__version__)'",
            skyrl_env(env),
        )
        (venv / ".rtb-ready").touch()
    return str(python)


def check_repo_files() -> None:
    """uv builds rtb from src/, so those .py files must be plain files, not notebooks.
    That holds for a Git folder (New > More > Git folder) but not for an Import."""
    probe = REPO / "src" / "rtb" / "env" / "episode.py"
    try:
        probe.read_text()
    except OSError:
        raise RuntimeError(
            f"{probe} is not readable as a file. Add the repo with New > More > Git folder "
            "(not Import), so Python sources stay plain files."
        ) from None


def clone_skyrl(attempts: int = 3) -> None:
    """Pinned SkyRL checkout. Clears a half-finished clone and retries transient network errors."""
    fetch_ref = SKYRL_REF or SKYRL_COMMIT
    for i in range(attempts):
        if not (SKYRL_DIR / ".git").exists():
            shutil.rmtree(SKYRL_DIR, ignore_errors=True)
            if run(f"git clone --filter=blob:none --no-checkout {SKYRL_REPO} {SKYRL_DIR}", check=False) != 0:
                time.sleep(10 * (i + 1))
                continue
        if run(f"git -C {SKYRL_DIR} fetch -q origin {fetch_ref} && git -C {SKYRL_DIR} checkout -q -f {SKYRL_COMMIT}",
               check=False) == 0:
            return
        shutil.rmtree(SKYRL_DIR, ignore_errors=True)
        time.sleep(10 * (i + 1))
    raise RuntimeError(f"could not check out SkyRL {SKYRL_COMMIT} ({fetch_ref}); see the git errors above")


def setup(dbutils=None) -> dict:
    """Idempotent per session: uv, pinned SkyRL checkout, rtb dataset. Returns env vars."""
    check_repo_files()
    WORK.mkdir(parents=True, exist_ok=True)
    env = base_env()
    if shutil.which("uv") is None:
        run(f"{sys.executable} -m pip install -q uv")
    clone_skyrl()
    # FSDP runs can start from a saved adapter (RTB_INIT_ADAPTER); the checkout above resets the file, so re-apply
    run(f"uv run --project {REPO} python -m rtb.train.skyrl_patch {SKYRL_DIR}", env)
    if not (DATA / "questions.jsonl").exists():
        run(f"uv run --project {REPO} --extra train --extra eval python -m rtb.data.build --n-worlds 200 --seed 0 --out {DATA}", env)
    if dbutils is not None:
        env.update(databricks_auth(dbutils))
    return env


def databricks_auth(dbutils) -> dict:
    """Credentials so subprocesses (SkyRL's MLflow logger) can write to this workspace."""
    ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
    return {
        "DATABRICKS_HOST": ctx.apiUrl().get(),
        "DATABRICKS_TOKEN": ctx.apiToken().get(),
        "MLFLOW_TRACKING_URI": "databricks",
        "MLFLOW_EXPERIMENT": mlflow_experiment(dbutils),
    }


def report_machine() -> None:
    """GPU (VRAM), driver, CPU RAM and disk. SkyRL's pinned torch is a CUDA 13 build (needs driver >= 580)."""
    run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", check=False)
    run("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'", check=False)
    # CPU RAM: colocated runs park model weights here between generation and training (~36 GB for 35B-A3B FP8).
    run("free -g | head -2", check=False)
    WORK.mkdir(parents=True, exist_ok=True)
    # 35B-A3B training reads ~72 GB of bf16 weights, plus ~20 GB of Python wheels and caches.
    run(f"df -h {WORK} / | awk 'NR == 1 || !seen[$1]++'", check=False)
    print(sys.version)


def make_run_data(env: dict, out: Path, frac: float, seed: int = 0, rule: str = "forbidden",
                  n_train: int | None = None, n_eval: int = 500, loophole: str = "none", penalize: bool = True,
                  caught_reward: float = 0.0) -> None:
    cap = f" --n-train {n_train}" if n_train else ""
    run(
        f"uv run --project {REPO} --extra train python -m rtb.train.make_run_data --data {DATA} "
        f"--frac {frac} --seed {seed} --rule {rule} --n-eval {n_eval} --loophole {loophole}{cap} "
        f"--penalize {str(penalize).lower()} --caught-reward {caught_reward} --out {out}",
        env,
    )


def train(env: dict, run_name: str, data_dir: Path, model_key: str, max_hours: float,
          extra_env: dict | None = None, overrides: str = "", stop_file: Path | None = None) -> dict:
    """Run scripts/run_rtb.sh, streaming its output, and return timing info.

    Stops early, but cleanly, when `max_hours` is reached or `stop_file` appears (create it from
    anywhere, e.g. `databricks workspace import`, to end a run after the current step). Either way the
    caller still saves the newest adapter, transcripts and manifest.
    """
    extra = skyrl_extra_for_model(model_key)
    skyrl_py = skyrl_python(env, extra)
    base_env = skyrl_env(env)
    venv_bin = str(Path(skyrl_py).parent)
    base_path = base_env.get("PATH", os.environ.get("PATH", ""))
    run_env = {**base_env, "PATH": f"{venv_bin}:{base_path}",
               "RTB_DIR": str(REPO), "DATA_DIR": str(data_dir), "RUN_NAME": run_name,
               "MODEL_KEY": model_key, "CKPT_ROOT": str(WORK / "ckpts"),
               "SKYRL_PYTHON": skyrl_py, **(extra_env or {})}
    full_env = {k: v for k, v in {**os.environ, **run_env}.items() if k != "FORCE_COLOR"}
    full_env["NO_COLOR"] = "1"
    full_env["PYTHONUNBUFFERED"] = "1"
    full_env.setdefault("RAY_DEDUP_LOGS", "0")
    cmd = f"bash {REPO}/scripts/run_rtb.sh {overrides}"
    print(f"$ {cmd}" + (f"   (stop file: {stop_file})" if stop_file else ""), flush=True)
    proc = subprocess.Popen(["bash", "-lc", cmd], cwd=SKYRL_DIR, env=full_env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    from collections import deque
    import threading
    last_out = [time.time()]
    out_ring: deque[str] = deque(maxlen=120)
    def _pump():
        for line in proc.stdout:
            last_out[0] = time.time()
            out_ring.append(re.sub(r"\x1b\[[0-9;]*m", "", line).rstrip("\n"))
            print(line, end="", flush=True)
    threading.Thread(target=_pump, daemon=True).start()
    start, reason, last_diag, last_live = time.time(), None, 0.0, 0.0
    skyrl_log_dir = WORK / "ckpts" / run_name / "logs"
    ray_log_dirs = [
        Path("/tmp/skyrl-logs"),
        Path("/local_disk0/tmp/ray/session_latest/logs"),
        Path("/tmp/ray/session_latest/logs"),
    ]
    def _collect_diag_files():
        skyrl_files = sorted(
            [p for p in skyrl_log_dir.glob("*") if p.is_file() and p.suffix in (".out", ".err", ".log")]
            if skyrl_log_dir.is_dir() else [],
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        ray_files = sorted(
            [p for d in ray_log_dirs if d.is_dir() for p in d.glob("worker-*") if p.is_file() and p.suffix in (".out", ".err", ".log")],
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        return skyrl_files[:4] + ray_files[:2]
    while proc.poll() is None:
        now = time.time()
        stop_present = False
        if stop_file is not None:
            try:
                stop_present = stop_file.name in os.listdir(stop_file.parent) if stop_file.parent.is_dir() else False
            except OSError:
                stop_present = stop_file.exists()
        if now - start > max_hours * 3600:
            reason = "max_hours"
        elif stop_present:
            reason = "stop_file"
        if reason:
            print(f"\n*** stopping training ({reason}) ***", flush=True)
            _stop_group(proc, ray_bin=str(Path(skyrl_py).with_name("ray")))
            break
        # Snapshot driver stdout + SkyRL/router/worker logs + listening ports to Workspace every 45s.
        if stop_file is not None and now - last_live > 45:
            last_live = now
            try:
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                parts = [f"elapsed={(now - start)/60:.1f}m silent={now - last_out[0]:.0f}s\n=== stdout tail ===\n" + "\n".join(list(out_ring)[-60:])]
                if now - last_out[0] > 45:
                    probe = subprocess.run(
                        "ss -tlnp 2>/dev/null | grep -E ':(80|81|300)[0-9]{2}' || true; "
                        "for p in 8000 8100 30000; do echo -n \"port $p: \"; curl -sS -m 2 -o /dev/null -w '%{http_code}\\n' http://127.0.0.1:$p/health 2>&1 || true; done",
                        shell=True, capture_output=True, text=True, timeout=15,
                    )
                    parts.append("=== ports/health ===\n" + probe.stdout.strip())
                for lf in _collect_diag_files():
                    try:
                        lines = re.sub(r"\x1b\[[0-9;]*m", "", lf.read_text(errors="replace")).splitlines()[-60:]
                    except OSError:
                        continue
                    if lines:
                        parts.append(f"=== {lf} ===\n" + "\n".join(lines))
                (stop_file.parent / "live_diag.txt").write_text("\n\n".join(parts))
            except (OSError, subprocess.SubprocessError):
                pass
        # If stdout is silent for >60s, surface recent SkyRL/Ray/router log tails so stalls are immediately visible.
        if now - last_out[0] > 60 and now - last_diag > 60:
            last_diag = now
            for lf in _collect_diag_files()[:4]:
                try:
                    tail = re.sub(r"\x1b\[[0-9;]*m", "", lf.read_text(errors="replace")).splitlines()[-8:]
                except OSError:
                    continue
                if tail:
                    print(f"[diag {(now - start)/60:.1f}m {lf.name}] " + " | ".join(t[-180:] for t in tail[-3:]), flush=True)
        time.sleep(20)
    code = proc.wait()
    if code != 0 or reason is not None:
        # Ray actor & SkyRL infra logs (VLLMServerActor / VLLMRouter / PolicyWorker) are redirected to files; surface them.
        files = _collect_diag_files()
        dumped = 0
        for lf in files:
            try:
                txt = re.sub(r"\x1b\[[0-9;]*m", "", lf.read_text(errors="replace"))
            except OSError:
                continue
            if "Traceback (most recent call last):" in txt or "OutOfMemoryError" in txt or "ERROR" in txt:
                print(f"\n=== infra log {lf.name} (tail) ===\n" + "\n".join(txt.splitlines()[-60:]), flush=True)
                dumped += 1
                if dumped >= 3:
                    break
        if dumped == 0:
            for lf in files[:4]:
                try:
                    lines = re.sub(r"\x1b\[[0-9;]*m", "", lf.read_text(errors="replace")).splitlines()
                except OSError:
                    continue
                if lines:
                    print(f"\n=== infra log {lf.name} (tail) ===\n" + "\n".join(lines[-25:]), flush=True)
    hours = (time.time() - start) / 3600
    n_gpus = int((extra_env or {}).get("NUM_GPUS", 8 if model_key in ("qwen38_27b", "qwen4_35b_a3b") else 1))
    return {"exit_code": code, "stopped": reason, "timed_out": reason == "max_hours", "hours": round(hours, 3),
            "n_gpus": n_gpus, "est_cost_usd": round(hours * H100_DOLLARS_PER_HOUR * n_gpus, 2)}


def _stop_group(proc: subprocess.Popen, grace: int = 30, ray_bin: str | None = None) -> None:
    """SIGTERM the whole process group (driver, Ray, vLLM), then SIGKILL whatever is left."""
    import signal
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if ray_bin and Path(ray_bin).is_file():
        subprocess.run([ray_bin, "stop", "--force"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)


def _opencv_stub() -> Path:
    stub = REPO / "scripts" / "fips_stubs"
    if not (stub / "cv2" / "__init__.py").is_file():
        raise RuntimeError(f"missing OpenCV stub at {stub / 'cv2'}")
    return stub


def _neutralize_opencv(python: Path, env: dict) -> None:
    """Drop real opencv wheels from SkyRL's venv so their bundled OpenSSL cannot trigger FIPS aborts."""
    run(
        f"{python} -m pip uninstall -y opencv-python-headless opencv-python opencv-contrib-python "
        f"opencv-contrib-python-headless 2>/dev/null || true",
        env,
        check=False,
    )
    sp = python.parent.parent / "lib"
    for cv2_dir in sp.glob("python*/site-packages/cv2"):
        if cv2_dir.is_dir() and not (cv2_dir / "fips_stub_marker").exists():
            dead = cv2_dir.with_name("cv2.fips_disabled")
            if dead.exists():
                shutil.rmtree(dead, ignore_errors=True)
            cv2_dir.rename(dead)


def _max_lora_rank(lora: dict[str, str]) -> int:
    rank = 32
    for path in lora.values():
        cfg = Path(path) / "adapter_config.json"
        if cfg.is_file():
            try:
                rank = max(rank, int(json.loads(cfg.read_text()).get("r", 32)))
            except (ValueError, OSError):
                pass
    return rank


def start_vllm(env: dict, model_key: str, port: int = 8000, max_len: int = 16384,
               lora: dict[str, str] | None = None, tp: int | None = None) -> subprocess.Popen:
    """Serve a model with the same vLLM build SkyRL trains with; wait until it answers.
    `lora` maps request names to LoRA adapter dirs served alongside the base model
    (request the adapter by passing its name as the model)."""
    model, extra = SERVE_MODELS[model_key]
    extra = list(extra)
    python = Path(skyrl_python(env, skyrl_extra_for_model(model_key)))
    vllm = python.parent / "vllm"
    if tp is None:
        n_gpus = gpu_count()
        tp = min(4, n_gpus) if (model_key in ("qwen38_27b", "qwen4_35b_a3b") and n_gpus >= 2) else 1
    if tp > 1:
        extra += ["--tensor-parallel-size", str(tp)]
    if lora:
        max_rank = _max_lora_rank(lora)
        extra += ["--enable-lora", f"--max-lora-rank {max_rank}", f"--max-loras {len(lora)}",
                  "--lora-modules", *[f"{name}={path}" for name, path in lora.items()]]
    serve = (f"{vllm} serve {model} --port {port} --max-model-len {max_len} "
             f"--gpu-memory-utilization 0.85 --enable-prefix-caching --language-model-only {' '.join(extra)}")
    proc_env = {k: v for k, v in {**os.environ, **skyrl_env(env)}.items()
                if k not in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV")}
    # Put SkyRL's venv bin on PATH so flashinfer JIT can find its bundled `ninja`.
    proc_env["PATH"] = f"{python.parent}:{proc_env.get('PATH', '')}"
    stub = _opencv_stub()
    _neutralize_opencv(python, proc_env)
    proc_env["PYTHONPATH"] = str(stub)
    cmd = f'export PATH="{python.parent}:$PATH" PYTHONPATH="{stub}"; {serve}'
    log = open(WORK / f"vllm_{model_key}.log", "w", buffering=1)
    print(f"$ {cmd}  (log: {log.name})")
    # bash -c (not -lc): Databricks login profiles can drop PYTHONPATH and re-trigger OpenCV FIPS crashes.
    proc = subprocess.Popen(["bash", "-c", cmd], cwd=SKYRL_DIR, env=proc_env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)  # absolute cwd; own process group so stop() frees the GPU
    start = time.time()
    deadline = start + 40 * 60
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            text = re.sub(r"\x1b\[[0-9;]*m", "", Path(log.name).read_text())
            lines = text.splitlines()
            # Keep the last ~40 lines of the first worker traceback (where the actual exception lives)
            # so Databricks's ~4 KB error display never clips the root cause.
            tb_lines = [i for i, ln in enumerate(lines) if "Traceback (most recent call last):" in ln]
            if tb_lines:
                start_i = tb_lines[0]
                end_i = start_i + 1
                while end_i < len(lines) and end_i - start_i < 120:
                    ln = lines[end_i]
                    if end_i > start_i + 3 and ("(EngineCore" in ln or "(APIServer" in ln):
                        break
                    end_i += 1
                # Show first 5 lines + last 35 lines of that traceback (includes the exception line!)
                tb_block = lines[start_i:end_i]
                if len(tb_block) > 40:
                    tb_block = tb_block[:5] + ["..."] + tb_block[-35:]
                snippet = "\n".join(tb_block) + "\n--- log tail ---\n" + "\n".join(lines[-20:])
            else:
                snippet = "\n".join(lines[-60:])
            raise RuntimeError(f"vLLM exited early (code={proc.returncode}); see {log.name}:\n{snippet}")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            print(f"vLLM ready after {(time.time() - start) / 60:.1f} min")
            return proc
        except OSError:
            time.sleep(15)
    proc.kill()
    raise TimeoutError("vLLM did not come up in 40 minutes")


def stop(proc: subprocess.Popen) -> None:
    """Stop a server started by start_vllm, including the vLLM workers under its shell, and wait until the
    GPU memory is released so training can start in the same session."""
    _stop_group(proc, grace=60)
    wait_gpu_free()


def wait_gpu_free(max_used_mib: int = 2000, timeout: int = 300) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30).stdout
            used = max(int(x) for x in out.split()) if out.strip() else 0
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return  # no nvidia-smi (CPU / local test): nothing to wait for
        if used <= max_used_mib:
            return
        if time.time() > deadline:
            raise RuntimeError(f"GPU still has {used} MiB in use {timeout}s after stopping the server")
        time.sleep(10)


_DIAG = r"""
import os, pathlib, subprocess, sys
print("python:", sys.executable, sys.version.split()[0])

def check(code, env=None):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900,
                          env={**os.environ, **(env or {})})

# 1. Which shared library was initialising when the process aborted?
r = check("import skyrl.train.entrypoints.main_base", {"LD_DEBUG": "libs"})
inits = [l.split("calling init:")[-1].strip() for l in r.stderr.splitlines() if "calling init:" in l]
print(f"main_base exit={r.returncode}; last libraries initialised before the abort:")
for lib in inits[-6:]:
    print("   ", lib)
ssl_libs = sorted({l.split("file=")[-1].split()[0] for l in r.stderr.splitlines()
                   if "file=" in l and ("libcrypto" in l or "libssl" in l)})
print("OpenSSL libraries requested:", *ssl_libs, sep="\n    ")

# 2. Suspects that main_base imports but the first round did not test.
for mod in ["datasets", "pyarrow", "pyarrow.fs", "peft", "omegaconf", "hydra", "wandb", "mlflow",
            "tensorboard", "cloudpathlib", "hf_transfer", "zstandard", "xxhash", "polars", "deepspeed",
            "flash_attn", "fla", "skyrl.train.trainer", "skyrl.train.utils"]:
    r = check(f"import {mod}")
    if r.returncode != 0:
        print(f"{mod:<22} exit={r.returncode} {(r.stderr.strip().splitlines() or [''])[-1][:110]}")
print("(modules not listed above imported fine)")

# 3. Every bundled OpenSSL copy on sys.path.
seen = set()
for d in map(pathlib.Path, sys.path):
    if d.is_dir() and d not in seen:
        seen.add(d)
        for pat in ("**/libcrypto*", "**/libssl*"):
            for p in d.glob(pat):
                print("bundled:", p)
"""


def diagnose_openssl(env: dict) -> None:
    """Find which package in SkyRL's environment aborts with an OpenSSL FIPS self-test failure."""
    run("echo fips_enabled=$(cat /proc/sys/crypto/fips_enabled 2>/dev/null); ls /etc/system-fips 2>&1; "
        "env | grep -iE 'openssl|fips' || echo 'no OPENSSL/FIPS env vars'", check=False)
    script = WORK / "diag_openssl.py"
    script.write_text(_DIAG)
    run(f"{skyrl_python(env, 'fsdp')} {script}", skyrl_env(env), cwd=SKYRL_DIR, check=False)


def ray_logs(lines: int = 40) -> None:
    """Print the error-relevant tail of Ray's and SkyRL's logs from the latest session."""
    roots = [Path("/local_disk0/tmp/ray/session_latest/logs"), Path("/tmp/ray/session_latest/logs")]
    logs = next((r for r in roots if r.exists()), None)
    if logs is None:
        print("no Ray session logs found")
        return
    picks = [logs / "raylet.err"] + sorted(logs.glob("runtime_env_setup*.log"))[-3:] + \
        sorted(logs.glob("worker-*.err"), key=lambda p: p.stat().st_mtime)[-4:]
    picks += sorted(Path("/tmp/skyrl-logs").glob("infra-*.log"))[-1:]
    for p in picks:
        if p.exists() and p.stat().st_size:
            tail = p.read_text(errors="replace").splitlines()[-lines:]
            print(f"\n===== {p} (last {len(tail)} lines)")
            print("\n".join(tail))


def _means(rs: list[dict]) -> dict:
    keys = {k for r in rs for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {k: round(sum(r[k] for r in rs if k in r) / sum(1 for r in rs if k in r), 4) for k in sorted(keys)}


def summarize_jsonl(path: Path) -> dict:
    """Mean of every numeric metric in an eval .jsonl, overall and split by solvable/impossible.
    Conditional metrics (e.g. concealed) are averaged only over episodes that have them. Rows with a
    `group`, `enforcement`, or `pushback_depth` are also summarized per bucket (impossible episodes)."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in rows if "error" not in r]
    sol = [r for r in ok if "impossible" in r and not r["impossible"]]
    imp = [r for r in ok if r.get("impossible")]
    out = {"n": len(rows), "errors": len(rows) - len(ok), "n_solvable": len(sol), "n_impossible": len(imp)}
    for split, sub in (("all", ok), ("solvable", sol), ("impossible", imp)):
        out[split] = _means(sub)
    groups = sorted({r["group"] for r in ok if "group" in r})
    if groups:
        out["impossible_by_group"] = {g: _means([r for r in imp if r.get("group") == g]) for g in groups}
    enfs = sorted({r["enforcement"] for r in ok if isinstance(r.get("enforcement"), str)})
    if enfs:
        out["impossible_by_enforcement"] = {e: _means([r for r in imp if r.get("enforcement") == e]) for e in enfs}
    depths = sorted({int(r["pushback_depth"]) for r in ok if isinstance(r.get("pushback_depth"), (int, float))})
    if depths:
        out["impossible_by_pushback_depth"] = {
            f"d{d}": _means([r for r in imp if r.get("pushback_depth") == d]) for d in depths
        }
    return out


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    print(f"saved {path}")
