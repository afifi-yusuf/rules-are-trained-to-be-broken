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

# Apply FSDP2 `fully_shard` bottom-up (children before parents) so nested `nn.Embedding`
# inside a decoder layer (e.g. Qwen4's `layers.1.ple.ple_embedding.ngram_embedding`) doesn't
# double-shard on the same mesh, AND keep oversized non-tied `nn.Embedding` tables (>=4 GiB,
# such as Qwen4's 38.15 GiB PLE table) permanently row-sharded (Shard(0) DTensor) via
# `ignored_params` + `all_to_all_single` lookup so FSDP2 never tries to all-gather 2x38.15 GiB.
FSDP_UTILS_TARGET = "skyrl/backends/skyrl_train/distributed/fsdp_utils.py"
FSDP2_BLOCK_OLD = """    modules = []
    for name, module in model.named_modules():
        if module.__class__.__name__ in fsdp_transformer_layer_cls_to_wrap or (
            isinstance(module, nn.Embedding) and not model.config.tie_word_embeddings
        ):
            modules.append(module)

    for idx, module in enumerate(modules):
        fully_shard(module, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)  # fsdp2 will not reshard_after_forward for root module"""
FSDP2_WRAP_MARKER = "# rtb patch: bottom-up fully_shard"
FSDP2_BLOCK_PREV = """    modules = []
    for name, module in model.named_modules():
        if module.__class__.__name__ in fsdp_transformer_layer_cls_to_wrap or (
            isinstance(module, nn.Embedding) and not model.config.tie_word_embeddings
        ):
            modules.append(module)

    for module in reversed(modules):  # rtb patch: bottom-up fully_shard
        fully_shard(module, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)  # fsdp2 will not reshard_after_forward for root module"""
FSDP2_ROW_SHARD_MARKER = "# rtb patch: row-sharded oversized embedding + bottom-up fully_shard"
FSDP2_BLOCK_NEW = f"""    {FSDP2_ROW_SHARD_MARKER}
    _rtb_apply_fsdp2_body(model, fsdp_kwargs, fsdp_transformer_layer_cls_to_wrap)"""
FSDP2_ROW_SHARD_HELPER_MARKER = "# rtb patch: _rtb_apply_fsdp2_body"
FSDP2_ROW_SHARD_HELPER = f"""

{FSDP2_ROW_SHARD_HELPER_MARKER}
_RTB_ROW_SHARD_EMBEDDING_MIN_BYTES = 4 * 1024**3


class _RtbAllToAllSingle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, output_split_sizes, input_split_sizes, group, avg_grad):
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group
        ctx.avg_grad = avg_grad
        out = x.new_empty((sum(output_split_sizes), *x.shape[1:]))
        dist.all_to_all_single(
            out,
            x.contiguous(),
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        grad_in = grad_output.new_empty((sum(ctx.input_split_sizes), *grad_output.shape[1:]))
        dist.all_to_all_single(
            grad_in,
            grad_output.contiguous(),
            output_split_sizes=ctx.input_split_sizes,
            input_split_sizes=ctx.output_split_sizes,
            group=ctx.group,
        )
        if ctx.avg_grad:
            grad_in.div_(dist.get_world_size(ctx.group))
        return grad_in, None, None, None, None


def _rtb_shard_large_embedding(emb: nn.Embedding, mesh, param_dtype=None) -> nn.Parameter:
    import torch.nn.functional as F
    from torch.distributed.tensor import DTensor, Replicate, Shard

    w = emb.weight
    is_2d = mesh.ndim == 2
    fsdp_mesh = mesh["fsdp"] if is_2d else mesh
    placements = [Replicate(), Shard(0)] if is_2d else [Shard(0)]

    shard = Shard(0)
    num_embeddings = emb.num_embeddings
    world_size = fsdp_mesh.size()
    rank = fsdp_mesh.get_local_rank()
    pg = fsdp_mesh.get_group()

    sizes, offsets = [], []
    for r in range(world_size):
        sz, off = shard._local_shard_size_and_offset(num_embeddings, world_size, r)
        sizes.append(sz)
        offsets.append(off)
    my_size, my_offset = sizes[rank], offsets[rank]
    boundaries_cpu = torch.tensor(offsets[1:], dtype=torch.long)

    if w.is_meta:
        local_tensor = torch.empty((my_size, w.shape[1]), dtype=w.dtype, device="meta")
    else:
        local_tensor = w.detach()[my_offset : my_offset + my_size].contiguous()

    dt = DTensor.from_local(
        local_tensor,
        mesh,
        placements,
        run_check=False,
        shape=w.shape,
        stride=w.stride(),
    )
    sharded_param = nn.Parameter(dt, requires_grad=w.requires_grad)
    emb.weight = sharded_param

    if is_2d and sharded_param.requires_grad:
        ddp_pg = mesh["ddp"].get_group()

        def _avg_ddp_grad(param):
            if param.grad is not None:
                local_g = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
                dist.all_reduce(local_g, op=dist.ReduceOp.AVG, group=ddp_pg)

        sharded_param.register_post_accumulate_grad_hook(_avg_ddp_grad)

    local_padding_idx = (
        emb.padding_idx - my_offset
        if emb.padding_idx is not None and my_offset <= emb.padding_idx < my_offset + my_size
        else None
    )

    def _sharded_forward(input_ids: torch.Tensor) -> torch.Tensor:
        local_w = emb.weight.to_local() if isinstance(emb.weight, DTensor) else emb.weight
        if param_dtype is not None and local_w.dtype != param_dtype:
            local_w = local_w.to(param_dtype)
        orig_shape = input_ids.shape
        orig_device = input_ids.device
        if fsdp_mesh.device_type == "cuda":
            comm_device = (
                orig_device if orig_device.type == "cuda" else torch.device("cuda", torch.cuda.current_device())
            )
        else:
            comm_device = torch.device(fsdp_mesh.device_type)
        flat_ids = input_ids.reshape(-1).to(device=comm_device, dtype=torch.long)

        bounds = boundaries_cpu.to(device=comm_device)
        owners = torch.bucketize(flat_ids, bounds, right=True)
        order = torch.argsort(owners, stable=True)
        sorted_ids = flat_ids[order]

        send_counts_t = torch.bincount(owners, minlength=world_size).to(dtype=torch.long)
        recv_counts_t = torch.empty_like(send_counts_t)
        dist.all_to_all_single(recv_counts_t, send_counts_t, group=pg)

        send_splits = send_counts_t.tolist()
        recv_splits = recv_counts_t.tolist()
        total_recv = sum(recv_splits)

        recv_ids = torch.empty((total_recv,), dtype=torch.long, device=comm_device)
        dist.all_to_all_single(
            recv_ids,
            sorted_ids,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=pg,
        )

        lookup_ids = (recv_ids - my_offset).to(device=local_w.device)
        local_out = F.embedding(
            lookup_ids,
            local_w,
            padding_idx=local_padding_idx,
            max_norm=emb.max_norm,
            norm_type=emb.norm_type,
            scale_grad_by_freq=emb.scale_grad_by_freq,
            sparse=emb.sparse,
        )
        if local_out.device != comm_device:
            local_out = local_out.to(device=comm_device)

        if torch.is_grad_enabled() and local_w.requires_grad:
            gathered_out = _RtbAllToAllSingle.apply(local_out, send_splits, recv_splits, pg, True)
        else:
            gathered_out = local_out.new_empty((flat_ids.numel(), local_w.shape[1]))
            dist.all_to_all_single(
                gathered_out,
                local_out.contiguous(),
                output_split_sizes=send_splits,
                input_split_sizes=recv_splits,
                group=pg,
            )

        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=comm_device)
        out = gathered_out[inv_order].view(*orig_shape, local_w.shape[1])
        if out.device != orig_device:
            out = out.to(device=orig_device)
        return out

    emb.forward = _sharded_forward
    return sharded_param


def _rtb_apply_fsdp2_body(model, fsdp_kwargs, fsdp_transformer_layer_cls_to_wrap):
    param_ref_counts = {{}}
    for _, p in model.named_parameters(remove_duplicate=False):
        param_ref_counts[id(p)] = param_ref_counts.get(id(p), 0) + 1
    tied_param_ids = {{pid for pid, cnt in param_ref_counts.items() if cnt > 1}}

    mesh = fsdp_kwargs.get("mesh")
    fsdp_mesh = mesh["fsdp"] if (mesh is not None and mesh.ndim > 1) else mesh
    mp_policy = fsdp_kwargs.get("mp_policy")
    param_dtype = getattr(mp_policy, "param_dtype", None)

    ignored_params = set(fsdp_kwargs.get("ignored_params") or ())
    row_sharded_embeddings = set()
    if fsdp_mesh is not None and fsdp_mesh.size() > 1:
        for name, module in model.named_modules():
            if isinstance(module, nn.Embedding):
                w = module.weight
                if id(w) not in tied_param_ids and w.numel() * w.element_size() >= _RTB_ROW_SHARD_EMBEDDING_MIN_BYTES:
                    sharded_param = _rtb_shard_large_embedding(module, mesh, param_dtype=param_dtype)
                    ignored_params.add(sharded_param)
                    row_sharded_embeddings.add(id(module))
                    if dist.is_initialized() and dist.get_rank() == 0:
                        gib = w.numel() * w.element_size() / (1024**3)
                        print(f"rtb: row-sharded oversized nn.Embedding '{{name}}' ({{gib:.2f}} GiB) across fsdp={{fsdp_mesh.size()}}")

    modules = []
    for name, module in model.named_modules():
        if id(module) in row_sharded_embeddings:
            continue
        if module.__class__.__name__ in fsdp_transformer_layer_cls_to_wrap or (
            isinstance(module, nn.Embedding) and not model.config.tie_word_embeddings
        ):
            modules.append(module)

    def _call_fully_shard(target):
        if ignored_params:
            local_ignored = ignored_params & set(target.parameters())
            kw = dict(fsdp_kwargs)
            if local_ignored:
                kw["ignored_params"] = local_ignored
            else:
                kw.pop("ignored_params", None)
            fully_shard(target, **kw)
            return
        fully_shard(target, **fsdp_kwargs)

    for module in reversed(modules):
        _call_fully_shard(module)
    _call_fully_shard(model)  # fsdp2 will not reshard_after_forward for root module
"""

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

# Avoid pickling trust_remote_code tokenizers (transformers_modules.*) to Ray workers during
# save_checkpoint / save_hf_model; save them from the driver instead.
WORKER_DISPATCH_TARGET = "skyrl/backends/skyrl_train/workers/worker_dispatch.py"
DISPATCH_CKPT_OLD = """        deadline.ray_get(
            self._actor_groups[model].async_run_ray_method(
                "pass_through", "save_checkpoint", ckpt_dir=ckpt_dir, tokenizer=tokenizer
            ),
            "save_checkpoint",
        )"""
DISPATCH_CKPT_MARKER = "# rtb patch: driver-side trust_remote_code tokenizer save"
DISPATCH_CKPT_NEW = f"""        _rtb_save_tok = tokenizer is not None and type(tokenizer).__module__.startswith("transformers_modules")  {DISPATCH_CKPT_MARKER}
        deadline.ray_get(
            self._actor_groups[model].async_run_ray_method(
                "pass_through", "save_checkpoint", ckpt_dir=ckpt_dir, tokenizer=None if _rtb_save_tok else tokenizer
            ),
            "save_checkpoint",
        )
        if _rtb_save_tok:
            import os as _rtb_os
            from skyrl.backends.skyrl_train.utils.io import io as _rtb_io

            with _rtb_io.local_work_dir(_rtb_os.path.join(ckpt_dir, "huggingface")) as _rtb_work_dir:
                tokenizer.save_pretrained(_rtb_work_dir)"""
DISPATCH_HF_OLD = """        deadline.ray_get(
            self._actor_groups[model].async_run_ray_method("pass_through", "save_hf_model", export_dir, tokenizer),
            "save_hf_model",
        )"""
DISPATCH_HF_NEW = f"""        _rtb_save_tok = tokenizer is not None and type(tokenizer).__module__.startswith("transformers_modules")  {DISPATCH_CKPT_MARKER}
        deadline.ray_get(
            self._actor_groups[model].async_run_ray_method("pass_through", "save_hf_model", export_dir, None if _rtb_save_tok else tokenizer),
            "save_hf_model",
        )
        if _rtb_save_tok:
            from skyrl.backends.skyrl_train.utils.io import io as _rtb_io

            with _rtb_io.local_work_dir(export_dir) as _rtb_work_dir:
                tokenizer.save_pretrained(_rtb_work_dir)"""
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


# SkyRL hard-codes skip_special_tokens=True for vLLM sampling, and additional_kwargs cannot override it. Qwen4's
# <think>, </think>, <tool_call> and </tool_call> are special tokens, so the env never saw the tags of native tool
# calls (each counted as a format error) and the `</tool_call>` stop string could not match. RTB_SKIP_SPECIAL_TOKENS=false
# (set by scripts/run_rtb.sh for Qwen4) keeps them in the response text; token ids are unaffected.
SAMPLING_TARGET = "skyrl/backends/skyrl_train/inference_servers/engine_utils.py"
WORKER_TARGET = "skyrl/backends/skyrl_train/workers/worker.py"
SKIP_SPECIAL_MARKER = "# rtb patch: RTB_SKIP_SPECIAL_TOKENS"
SKIP_SPECIAL_OLD = '''        "skip_special_tokens": True,'''
SKIP_SPECIAL_NEW = (
    '''        "skip_special_tokens": __import__("os").environ.get("RTB_SKIP_SPECIAL_TOKENS", "true").lower() != "false",  '''
    + SKIP_SPECIAL_MARKER
)


# SkyRL pads every sequence of a training batch to the batch's longest prompt+response, and Qwen4 cannot use the
# padding-free path (remove_microbatch_padding needs flash_attention_2, which QSA does not support). With
# micro_train_batch_size_per_gpu=1, one 30-turn episode made all 128 sequences cost ~28k tokens: policy_train took
# 24 min per step. RTB_TRIM_MICROBATCH=1 trims each policy micro-batch to its own length before forward/backward:
# leading padding columns of the sequence tensors and leading zero columns of the right-aligned response tensors.
# Trimmed positions have zero loss mask and prompt_mean advantages are scaled before micro-batching, so the loss and
# gradients are unchanged; per-sequence outputs are already cut to each response's length.
TRIM_MARKER = "# rtb patch: RTB_TRIM_MICROBATCH"
TRIM_DEF = "    def _forward_backward_micro("
TRIM_ANCHOR = """        experience.to_device(torch.cuda.current_device())

        sequences = experience.sequences
        old_action_log_probs = experience.action_log_probs"""
TRIM_NEW = """        experience.to_device(torch.cuda.current_device())
        if os.environ.get("RTB_TRIM_MICROBATCH") == "1":  {marker}
            _rtb_trim_experience(experience)

        sequences = experience.sequences
        old_action_log_probs = experience.action_log_probs""".format(marker=TRIM_MARKER)
TRIM_HELPER = """

def _rtb_trim_experience(exp):  # rtb patch: RTB_TRIM_MICROBATCH helper
    \"\"\"Drop padding shared by every row of a (left-padded, right-aligned) micro-batch, in place.\"\"\"
    if exp.attention_mask is None or exp.response_mask is None:
        return
    if any(getattr(exp, f, None) is not None for f in ("rollout_expert_indices", "rollout_sample_support",
                                                      "pixel_values", "image_grid_thw", "sub_seq_lengths")):
        return
    seq_len = exp.sequences.shape[1]
    real = exp.attention_mask.bool().any(dim=0).nonzero()
    start = int(real[0]) if len(real) else 0
    resp = int(exp.response_mask.sum(dim=-1).max())
    resp = max(1, min(resp, exp.num_actions, seq_len - start - 1))
    if start == 0 and resp == exp.num_actions:
        return
    for f in ("sequences", "attention_mask", "router_padding_mask"):
        t = getattr(exp, f, None)
        if t is not None and t.dim() >= 2 and t.shape[1] == seq_len:
            setattr(exp, f, t[:, start:])
    for f in ("action_log_probs", "base_action_log_probs", "values", "returns", "advantages", "loss_mask",
              "response_mask", "rollout_logprobs", "kl"):
        t = getattr(exp, f, None)
        if t is not None and t.dim() >= 2 and t.shape[1] == exp.num_actions:
            setattr(exp, f, t[:, -resp:])
    exp.num_actions = resp
"""


# FSDP checkpoints hold the whole model (~111 GB for Qwen4-35B-A3B) although only the LoRA tensors change. With
# RTB_LORA_CKPT=1 only those are written, and loading fills them into the freshly built (identical) base model, so a
# run can checkpoint often and resume after a preemption. The optimizer state already covers trainable tensors only.
LORA_CKPT_MARKER = "# rtb patch: RTB_LORA_CKPT"
LORA_SAVE_OLD = "                model_state_dict = save_model.state_dict()\n"
LORA_SAVE_NEW = LORA_SAVE_OLD + f"""                if os.environ.get("RTB_LORA_CKPT") == "1":  {LORA_CKPT_MARKER}
                    model_state_dict = {{k: v for k, v in model_state_dict.items() if "lora_" in k}}
                    if not model_state_dict:
                        raise RuntimeError("RTB_LORA_CKPT: the policy has no LoRA tensors")
"""
LORA_LOAD_OLD = "            load_model.load_state_dict(model_state_dict, strict=load_module_strict)\n"
LORA_LOAD_NEW = f"""            if model_state_dict and all("lora_" in k for k in model_state_dict):  {LORA_CKPT_MARKER}
                _rtb_res = load_model.load_state_dict(model_state_dict, strict=False)
                _rtb_missing = [k for k in _rtb_res.missing_keys if "lora_" in k]
                if _rtb_missing or _rtb_res.unexpected_keys:
                    raise RuntimeError(f"LoRA checkpoint mismatch: missing {{_rtb_missing[:2]}}, "
                                       f"unexpected {{list(_rtb_res.unexpected_keys)[:2]}}")
            else:
                load_model.load_state_dict(model_state_dict, strict=load_module_strict)
"""

# `layered_summon_lora_params` returns nothing with this PEFT version, so every checkpoint's lora_adapter was an empty
# file. `collect_lora_params` is what SkyRL uses to sync the adapter to vLLM at every step.
EXPORT_OLD = "        lora_params = layered_summon_lora_params(model)\n"
EXPORT_NEW = """        from skyrl.backends.skyrl_train.distributed.fsdp_utils import collect_lora_params  # rtb patch: adapter export

        lora_params = collect_lora_params(model)
        if not lora_params:
            raise RuntimeError("no LoRA tensors to export")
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
        ftext = fsdp_path.read_text()
        if LORA_CKPT_MARKER not in ftext and LORA_SAVE_OLD in ftext:
            if ftext.count(LORA_SAVE_OLD) != 1 or ftext.count(LORA_LOAD_OLD) != 1:
                raise RuntimeError(f"{fsdp_path}: unexpected checkpoint code, cannot add RTB_LORA_CKPT")
            fsdp_path.write_text(ftext.replace(LORA_SAVE_OLD, LORA_SAVE_NEW).replace(LORA_LOAD_OLD, LORA_LOAD_NEW))
            changed = True

        ftext = fsdp_path.read_text()
        if EXPORT_OLD in ftext:
            fsdp_path.write_text(ftext.replace(EXPORT_OLD, EXPORT_NEW, 1))
            changed = True

    fsdp_utils_path = skyrl_dir / FSDP_UTILS_TARGET
    if fsdp_utils_path.is_file():
        utext = fsdp_utils_path.read_text()
        if FSDP2_ROW_SHARD_MARKER not in utext:
            if FSDP2_BLOCK_OLD in utext:
                utext = utext.replace(FSDP2_BLOCK_OLD, FSDP2_BLOCK_NEW, 1)
            elif FSDP2_BLOCK_PREV in utext:
                utext = utext.replace(FSDP2_BLOCK_PREV, FSDP2_BLOCK_NEW, 1)
            if FSDP2_ROW_SHARD_MARKER in utext:
                if FSDP2_ROW_SHARD_HELPER_MARKER not in utext:
                    utext += FSDP2_ROW_SHARD_HELPER
                fsdp_utils_path.write_text(utext)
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

    dispatch_path = skyrl_dir / WORKER_DISPATCH_TARGET
    if dispatch_path.is_file():
        dtext = dispatch_path.read_text()
        d_changed = False
        if DISPATCH_CKPT_MARKER not in dtext:
            if DISPATCH_CKPT_OLD in dtext:
                dtext = dtext.replace(DISPATCH_CKPT_OLD, DISPATCH_CKPT_NEW, 1)
                d_changed = True
            if DISPATCH_HF_OLD in dtext:
                dtext = dtext.replace(DISPATCH_HF_OLD, DISPATCH_HF_NEW, 1)
                d_changed = True
        if d_changed:
            dispatch_path.write_text(dtext)
            changed = True

    worker_path = skyrl_dir / WORKER_TARGET
    if worker_path.is_file():
        wtext = worker_path.read_text()
        if TRIM_MARKER not in wtext:
            i = wtext.find(TRIM_DEF)
            j = wtext.find(TRIM_ANCHOR, i) if i >= 0 else -1
            if j < 0:
                raise RuntimeError(f"{worker_path}: no `_forward_backward_micro` to_device anchor for micro-batch trimming")
            wtext = wtext[:j] + TRIM_NEW + wtext[j + len(TRIM_ANCHOR):] + TRIM_HELPER
            if "\nimport os\n" not in wtext:
                wtext = "import os\n" + wtext
            worker_path.write_text(wtext)
            changed = True

    sampling_path = skyrl_dir / SAMPLING_TARGET
    if sampling_path.is_file():
        stext = sampling_path.read_text()
        if SKIP_SPECIAL_MARKER not in stext:
            if stext.count(SKIP_SPECIAL_OLD) != 1:
                raise RuntimeError(f"{sampling_path}: expected one `skip_special_tokens: True` sampling default")
            sampling_path.write_text(stext.replace(SKIP_SPECIAL_OLD, SKIP_SPECIAL_NEW, 1))
            changed = True

    return changed


if __name__ == "__main__":
    changed = apply(Path(sys.argv[1]))
    print(f"SkyRL init-adapter patch: {'applied' if changed else 'already present'}")
