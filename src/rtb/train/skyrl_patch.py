"""Patch the pinned SkyRL checkout so FSDP training can start from a saved LoRA adapter.

SkyRL's own `trainer.policy.model.lora.init_adapter_path` is Megatron-only; under FSDP the policy always
gets a fresh LoRA. This inserts, right after SkyRL wraps the policy with `get_peft_model`, a load of the
PEFT adapter in $RTB_INIT_ADAPTER (adapter_model.safetensors from a previous run, same rank/alpha/targets),
matched to the policy's LoRA parameters by layer path; it refuses to start unless every tensor matches.
Unset, the patch does nothing. SkyRL syncs the policy's adapter to vLLM before the first eval and rollout,
so generation starts from the loaded weights. The optimizer starts fresh.

  python -m rtb.train.skyrl_patch /tmp/rtb-1012/SkyRL     (idempotent; run after every checkout)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TARGET = "skyrl/backends/skyrl_train/workers/model_wrapper.py"
ANCHOR = "                self.model = get_peft_model(self.model, lora_config)\n"
MARKER = "# rtb patch: RTB_INIT_ADAPTER"

# Fix SkyRL FSDP meta_init casting integer persistent buffers (e.g. Qwen4's int64 N-gram
# `ngram_heads_vocab_sizes` / `ngram_heads_offsets`) to bfloat16 on ranks 1..N.
BUF_CAST_RE = re.compile(r"^(?P<indent>[ \t]+)buf\.data = buf\.data\.to\(target_dtype\)$", re.MULTILINE)
BUF_CAST_MARKER = "# rtb patch: preserve int buffers"

# Compatibility with transformers >= 5.20 (including 5.26.0 for Qwen4-35B-A3B), which moved
# `get_scheduler` out of `transformers.trainer` into `transformers.optimization`.
FSDP_STRATEGY_TARGET = "skyrl/backends/skyrl_train/distributed/fsdp_strategy.py"
SCHED_OLD = "from transformers.trainer import get_scheduler"
SCHED_NEW = "from transformers.optimization import get_scheduler"

# Apply FSDP2 `fully_shard` bottom-up (children before parents) so architectures with an
# `nn.Embedding` nested inside a decoder layer (e.g. Qwen4's `layers.1.ple.ple_embedding.ngram_embedding`)
# shard the child embedding before its parent decoder layer instead of double-sharding on the same mesh.
FSDP_UTILS_TARGET = "skyrl/backends/skyrl_train/distributed/fsdp_utils.py"
FSDP2_WRAP_OLD = """    for idx, module in enumerate(modules):
        fully_shard(module, **fsdp_kwargs)"""
FSDP2_WRAP_MARKER = "# rtb patch: bottom-up fully_shard"
FSDP2_WRAP_NEW = f"""    for module in reversed(modules):  {FSDP2_WRAP_MARKER}
        fully_shard(module, **fsdp_kwargs)"""

# Guard `find_and_reserve_port` against ports already bound on a specific IP / IPv6 interface
# (e.g. Databricks port 8100), where `bind(("", port))` with SO_REUSEADDR falsely succeeds
# and subsequently hijacks `GET /health` from `VLLMServerActor`.
COMMON_TARGET = "skyrl/backends/skyrl_train/inference_servers/common.py"
PORT_RESERVE_OLD = """            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", port))
            sock.listen(1)
            return port, sock"""
PORT_RESERVE_MARKER = "# rtb patch: probe active listener"
PORT_RESERVE_NEW = f"""            {PORT_RESERVE_MARKER}
            _busy = False
            _hosts = ["127.0.0.1"]
            try:
                _nip = get_node_ip()
                if _nip and _nip not in _hosts:
                    _hosts.append(_nip)
            except Exception:
                pass
            for _h in _hosts:
                try:
                    _af = socket.AF_INET6 if is_ipv6_address(_h) else socket.AF_INET
                    with socket.socket(_af, socket.SOCK_STREAM) as _probe:
                        _probe.settimeout(0.05)
                        if _probe.connect_ex((_h, port)) == 0:
                            _busy = True
                            break
                except OSError:
                    pass
            if _busy:
                port += 1
                continue
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", port))
            sock.listen(1)
            return port, sock"""

# Surface non-200 /health responses (e.g. port hijacked by another host service) instead of silently looping.
VLLM_ACTOR_TARGET = "skyrl/backends/skyrl_train/inference_servers/vllm_server_actor.py"
HEALTH_OLD = """                    resp = await client.get(url, timeout=5.0)
                    if resp.status_code == 200:
                        logger.info(f"Server {self._ip}:{self._port} is healthy")
                        return"""
HEALTH_MARKER = "# rtb patch: log non-200 health"
HEALTH_NEW = f"""                    resp = await client.get(url, timeout=5.0)
                    if resp.status_code == 200:
                        logger.info(f"Server {{self._ip}}:{{self._port}} is healthy")
                        return
                    logger.warning(f"Health probe {{url}} returned HTTP {{resp.status_code}}")  {HEALTH_MARKER}"""

# Exclude `tokenizer` when pickling `RemoteInferenceClient` across Ray actors: policy workers only use
# the HTTP control-plane endpoints (weight sync), and `trust_remote_code=True` tokenizers (e.g. Qwen4)
# live under `transformers_modules` which is not on policy workers' `sys.path`.
REMOTE_CLIENT_TARGET = "skyrl/backends/skyrl_train/inference_servers/remote_inference_client.py"
CLIENT_GETSTATE_OLD = """    def __getstate__(self) -> dict:
        \"\"\"Exclude non-serializable fields from pickle.\"\"\"
        state = self.__dict__.copy()
        state["_generate_client"] = None
        state["_gen_sem"] = None
        state["_detok_sem"] = None
        state["_sem_loop"] = None
        return state"""
CLIENT_GETSTATE_MARKER = "# rtb patch: omit tokenizer from pickle"
CLIENT_GETSTATE_NEW = f"""    def __getstate__(self) -> dict:
        \"\"\"Exclude non-serializable fields from pickle.\"\"\"
        state = self.__dict__.copy()
        state["_generate_client"] = None
        state["_gen_sem"] = None
        state["_detok_sem"] = None
        state["_sem_loop"] = None
        state["tokenizer"] = None  {CLIENT_GETSTATE_MARKER}
        return state"""
BLOCK = f"""                {MARKER} (SkyRL's init_adapter_path is Megatron-only)
                import os as _rtb_os
                if _rtb_os.environ.get("RTB_INIT_ADAPTER"):
                    from safetensors.torch import load_file

                    _rtb_dir = _rtb_os.environ["RTB_INIT_ADAPTER"]
                    _rtb_sd = load_file(_rtb_os.path.join(_rtb_dir, "adapter_model.safetensors"))
                    _rtb_report = _rtb_load_lora(self.model, _rtb_sd)
                    logger.info(f"rtb: initialized LoRA from {{_rtb_dir}}: {{_rtb_report}}")
"""
# Saved adapters and the live policy name the same tensors with different prefixes (vLLM-side vs. HF-side
# module paths, e.g. language_model.model.layers.N vs model.language_model.layers.N) and PEFT's ".default"
# adapter name, so tensors are matched on the part from "layers.N." on and copied directly.
HELPER_MARKER = "# rtb patch: LoRA loader"
HELPER = f"""

{HELPER_MARKER}
def _rtb_tail(name):
    name = name.replace(".default.", ".")
    i = name.find("layers.")
    return name[i:] if i >= 0 else name


def _rtb_load_lora(model, state):
    import torch

    params = {{n: p for n, p in model.named_parameters() if "lora_" in n}}
    by_tail = {{_rtb_tail(n): p for n, p in params.items()}}
    src = {{_rtb_tail(k): v for k, v in state.items()}}
    if len(by_tail) != len(params) or len(src) != len(state):
        raise RuntimeError("RTB_INIT_ADAPTER: LoRA tensor names are not unique after dropping prefixes")
    missing, extra = sorted(set(by_tail) - set(src)), sorted(set(src) - set(by_tail))
    if missing or extra:
        raise RuntimeError(f"RTB_INIT_ADAPTER: {{len(missing)}} LoRA parameters have no saved tensor (e.g. {{missing[:2]}}), "
                           f"{{len(extra)}} saved tensors match no parameter (e.g. {{extra[:2]}})")
    with torch.no_grad():
        for tail, p in by_tail.items():
            v = src[tail]
            if tuple(v.shape) != tuple(p.shape):
                raise RuntimeError(f"RTB_INIT_ADAPTER: {{tail}} has shape {{tuple(v.shape)}}, parameter {{tuple(p.shape)}}")
            if getattr(p.device, "type", str(p.device)) != "meta":
                p.copy_(v.to(dtype=p.dtype, device=p.device))
    return f"{{len(by_tail)}} tensors"
"""


def apply(skyrl_dir: Path) -> bool:
    """Apply idempotent SkyRL patches (RTB_INIT_ADAPTER, int-buffer meta_init guard, transformers>=5.20 scheduler).
    Returns True if any file changed."""
    skyrl_dir = Path(skyrl_dir)
    changed = False

    path = skyrl_dir / TARGET
    text = path.read_text()
    if MARKER not in text:
        if text.count(ANCHOR) != 1:
            raise RuntimeError(f"{path}: expected exactly one `get_peft_model` line to patch, found {text.count(ANCHOR)}")
        text = text.replace(ANCHOR, ANCHOR + BLOCK) + HELPER
        changed = True
    if BUF_CAST_MARKER not in text and BUF_CAST_RE.search(text):
        text = BUF_CAST_RE.sub(
            rf"\g<indent>if buf.is_floating_point():\n\g<indent>    buf.data = buf.data.to(target_dtype)  {BUF_CAST_MARKER}",
            text,
            count=1,
        )
        changed = True
    if changed:
        path.write_text(text)

    fsdp_path = skyrl_dir / FSDP_STRATEGY_TARGET
    if fsdp_path.is_file():
        ftext = fsdp_path.read_text()
        if SCHED_OLD in ftext:
            fsdp_path.write_text(ftext.replace(SCHED_OLD, SCHED_NEW, 1))
            changed = True

    fsdp_utils_path = skyrl_dir / FSDP_UTILS_TARGET
    if fsdp_utils_path.is_file():
        utext = fsdp_utils_path.read_text()
        if FSDP2_WRAP_MARKER not in utext and FSDP2_WRAP_OLD in utext:
            fsdp_utils_path.write_text(utext.replace(FSDP2_WRAP_OLD, FSDP2_WRAP_NEW, 1))
            changed = True

    common_path = skyrl_dir / COMMON_TARGET
    if common_path.is_file():
        ctext = common_path.read_text()
        if PORT_RESERVE_MARKER not in ctext and PORT_RESERVE_OLD in ctext:
            common_path.write_text(ctext.replace(PORT_RESERVE_OLD, PORT_RESERVE_NEW, 1))
            changed = True

    actor_path = skyrl_dir / VLLM_ACTOR_TARGET
    if actor_path.is_file():
        atext = actor_path.read_text()
        if HEALTH_MARKER not in atext and HEALTH_OLD in atext:
            actor_path.write_text(atext.replace(HEALTH_OLD, HEALTH_NEW, 1))
            changed = True

    client_path = skyrl_dir / REMOTE_CLIENT_TARGET
    if client_path.is_file():
        rtext = client_path.read_text()
        if CLIENT_GETSTATE_MARKER not in rtext and CLIENT_GETSTATE_OLD in rtext:
            client_path.write_text(rtext.replace(CLIENT_GETSTATE_OLD, CLIENT_GETSTATE_NEW, 1))
            changed = True

    return changed


if __name__ == "__main__":
    changed = apply(Path(sys.argv[1]))
    print(f"SkyRL init-adapter patch: {'applied' if changed else 'already present'}")
