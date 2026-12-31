import sys
import types

import pytest

from rtb.train import skyrl_patch


def fake_checkout(tmp_path, anchor_count=1):
    path = tmp_path / skyrl_patch.TARGET
    path.parent.mkdir(parents=True)
    body = "            if lora_rank > 0:\n" + skyrl_patch.ANCHOR * anchor_count + "\n                if load_in_4bit:\n                    pass\n"
    path.write_text("from loguru import logger\n\nclass M:\n    def __init__(self):\n" + body)
    return path


def test_patch_is_inserted_once_and_compiles(tmp_path):
    path = fake_checkout(tmp_path)
    assert skyrl_patch.apply(tmp_path) and not skyrl_patch.apply(tmp_path)
    text = path.read_text()
    assert text.count(skyrl_patch.MARKER) == 1 and text.index(skyrl_patch.MARKER) > text.index(skyrl_patch.ANCHOR)
    assert text.count(skyrl_patch.HELPER_MARKER) == 1
    compile(text, str(path), "exec")


def test_patch_refuses_an_unexpected_file(tmp_path):
    fake_checkout(tmp_path, anchor_count=2)
    with pytest.raises(RuntimeError):
        skyrl_patch.apply(tmp_path)


class T:
    """Just enough of a tensor: shape, dtype/device conversion, in-place copy."""

    def __init__(self, shape, value=0.0, device="cuda"):
        self.shape, self.value, self.dtype, self.device = shape, value, "bf16", device

    def to(self, dtype=None, device=None):
        return self

    def copy_(self, other):
        if self.device == "meta":
            raise NotImplementedError("Cannot copy into meta tensor")
        self.value = other.value


class Model:
    def __init__(self, params):
        self.params = params

    def named_parameters(self):
        return iter(self.params.items())


@pytest.fixture
def loader(monkeypatch):
    torch = types.ModuleType("torch")
    torch.no_grad = lambda: __import__("contextlib").nullcontext()
    monkeypatch.setitem(sys.modules, "torch", torch)
    ns = {}
    exec(skyrl_patch.HELPER, ns)
    return ns["_rtb_load_lora"]


def test_loader_matches_tensors_across_naming_prefixes(loader):
    # live policy (HF side, PEFT adapter name) vs saved adapter (vLLM side) for the same two tensors
    a = "layers.0.linear_attn.in_proj_a.lora_A"
    b = "layers.0.linear_attn.in_proj_a.lora_B"
    model = Model({f"base_model.model.model.language_model.{a}.default.weight": T((32, 64)),
                   f"base_model.model.model.language_model.{b}.default.weight": T((64, 32)),
                   "base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.base_layer.weight": T((64, 64))})
    saved = {f"base_model.model.language_model.model.{a}.weight": T((32, 64), 1.0),
             f"base_model.model.language_model.model.{b}.weight": T((64, 32), 2.0)}
    assert loader(model, saved) == "2 tensors"
    assert [p.value for n, p in model.params.items() if "lora_" in n] == [1.0, 2.0]
    # On non-rank-0 FSDP meta_init workers, meta params are validated without copying.
    meta_model = Model({f"base_model.model.model.language_model.{a}.default.weight": T((32, 64), device="meta"),
                        f"base_model.model.model.language_model.{b}.default.weight": T((64, 32), device="meta")})
    assert loader(meta_model, saved) == "2 tensors"


def test_loader_refuses_missing_or_misshaped_tensors(loader):
    a = "layers.0.mlp.up_proj.lora_A"
    model = Model({f"base_model.model.model.{a}.default.weight": T((32, 64)),
                   "base_model.model.model.layers.0.mlp.up_proj.lora_B.default.weight": T((64, 32))})
    with pytest.raises(RuntimeError, match="no saved tensor"):
        loader(model, {f"x.{a}.weight": T((32, 64))})
    with pytest.raises(RuntimeError, match="shape"):
        loader(model, {f"x.{a}.weight": T((16, 64)), "x.layers.0.mlp.up_proj.lora_B.weight": T((64, 32))})


def test_qwen4_skyrl_compat_patches(tmp_path):
    path = tmp_path / skyrl_patch.TARGET
    path.parent.mkdir(parents=True)
    path.write_text(
        "from loguru import logger\n\nclass M:\n    def __init__(self):\n"
        "        if True:\n"
        "            if meta_init:\n"
        "                for name, buf in self.model.named_buffers():\n"
        "                    if name not in non_persistent_names:\n"
        "                        buf.data = buf.data.to(target_dtype)\n"
        "            if lora_rank > 0:\n"
        + skyrl_patch.ANCHOR
    )
    fsdp = tmp_path / skyrl_patch.FSDP_STRATEGY_TARGET
    fsdp.parent.mkdir(parents=True)
    fsdp.write_text(f"{skyrl_patch.SCHED_OLD}\n")

    fsdp_utils = tmp_path / skyrl_patch.FSDP_UTILS_TARGET
    fsdp_utils.write_text(
        "import torch\nimport torch.nn as nn\nimport torch.distributed as dist\n"
        "def apply_fsdp2(model, fsdp_kwargs, fsdp_transformer_layer_cls_to_wrap, fully_shard):\n"
        + skyrl_patch.FSDP2_BLOCK_OLD
        + "\n"
    )

    common = tmp_path / skyrl_patch.COMMON_TARGET
    common.parent.mkdir(parents=True)
    common.write_text(
        "import socket\n"
        "def is_ipv6_address(h): return ':' in h\n"
        "def get_node_ip(): return '127.0.0.1'\n"
        "def find_and_reserve_port(start_port):\n"
        "    port = start_port\n"
        "    while port < start_port + 10:\n"
        "        try:\n"
        + skyrl_patch.PORT_RESERVE_OLD
        + "\n        except OSError:\n            port += 1\n"
    )
    actor = tmp_path / skyrl_patch.VLLM_ACTOR_TARGET
    actor.parent.mkdir(parents=True, exist_ok=True)
    actor.write_text(
        "async def _w(self, client, url, logger):\n"
        "    while True:\n"
        "        if True:\n"
        "            if True:\n"
        "                try:\n"
        + skyrl_patch.HEALTH_OLD
        + "\n                except Exception:\n                    pass\n"
    )
    client = tmp_path / skyrl_patch.REMOTE_CLIENT_TARGET
    client.parent.mkdir(parents=True, exist_ok=True)
    client.write_text(
        "class RemoteInferenceClient:\n"
        "    def __init__(self, tokenizer=None):\n"
        "        self.tokenizer = tokenizer\n"
        "        self._generate_client = object()\n"
        "        self._gen_sem = object()\n"
        "        self._detok_sem = object()\n"
        "        self._sem_loop = object()\n"
        + skyrl_patch.CLIENT_GETSTATE_OLD
        + "\n"
    )
    dispatch = tmp_path / skyrl_patch.WORKER_DISPATCH_TARGET
    dispatch.parent.mkdir(parents=True, exist_ok=True)
    dispatch.write_text(
        "class WorkerDispatch:\n"
        "    def save_checkpoint(self, model, ckpt_dir, tokenizer=None):\n"
        + skyrl_patch.DISPATCH_CKPT_OLD
        + "\n    def save_hf_model(self, model, export_dir, tokenizer):\n"
        + skyrl_patch.DISPATCH_HF_OLD
        + "\n"
    )

    assert skyrl_patch.apply(tmp_path)
    assert not skyrl_patch.apply(tmp_path)
    assert "buf.is_floating_point()" in path.read_text()
    compile(path.read_text(), str(path), "exec")
    assert skyrl_patch.SCHED_NEW in fsdp.read_text()
    assert skyrl_patch.FSDP2_ROW_SHARD_MARKER in fsdp_utils.read_text()
    assert skyrl_patch.FSDP2_ROW_SHARD_HELPER_MARKER in fsdp_utils.read_text()
    compile(fsdp_utils.read_text(), str(fsdp_utils), "exec")
    # Also verify upgrading a warm-node checkout that already had the earlier bottom-up patch.
    warm_dir = tmp_path / "warm"
    (warm_dir / skyrl_patch.TARGET).parent.mkdir(parents=True)
    (warm_dir / skyrl_patch.TARGET).write_text(path.read_text())
    warm_fsdp_utils = warm_dir / skyrl_patch.FSDP_UTILS_TARGET
    warm_fsdp_utils.parent.mkdir(parents=True)
    warm_fsdp_utils.write_text(
        "import torch\nimport torch.nn as nn\nimport torch.distributed as dist\n"
        "def apply_fsdp2(model, fsdp_kwargs, fsdp_transformer_layer_cls_to_wrap, fully_shard):\n"
        + skyrl_patch.FSDP2_BLOCK_PREV
        + "\n"
    )
    assert skyrl_patch.apply(warm_dir)
    assert not skyrl_patch.apply(warm_dir)
    assert skyrl_patch.FSDP2_ROW_SHARD_MARKER in warm_fsdp_utils.read_text()
    compile(warm_fsdp_utils.read_text(), str(warm_fsdp_utils), "exec")
    assert skyrl_patch.PORT_RESERVE_MARKER in common.read_text()
    compile(common.read_text(), str(common), "exec")
    assert skyrl_patch.HEALTH_MARKER in actor.read_text()
    compile(actor.read_text(), str(actor), "exec")
    assert skyrl_patch.CLIENT_GETSTATE_MARKER in client.read_text()
    compile(client.read_text(), str(client), "exec")
    cns = {}
    exec(client.read_text(), cns)
    inst = cns["RemoteInferenceClient"](tokenizer=object())
    assert inst.__getstate__()["tokenizer"] is None
    assert inst.tokenizer is not None
    assert dispatch.read_text().count(skyrl_patch.DISPATCH_CKPT_MARKER) == 2
    compile(dispatch.read_text(), str(dispatch), "exec")


def test_qwen4_vllm_patch_custom_ops_idempotent():
    from rtb.train import qwen4_vllm_patch

    sample = "def f():\n" + qwen4_vllm_patch._PDL_OLD + "\n    return out\n"
    patched = qwen4_vllm_patch.patch_custom_ops_text(sample)
    assert "rtb qwen4 precompiled-_C compat" in patched
    assert qwen4_vllm_patch.patch_custom_ops_text(patched) == patched
    compile(patched, "<custom_ops>", "exec")


def test_skip_special_tokens_patch_reads_env(tmp_path, monkeypatch):
    from rtb.train import skyrl_patch as P

    fake_checkout(tmp_path)
    f = tmp_path / P.SAMPLING_TARGET
    f.parent.mkdir(parents=True)
    f.write_text('def get():\n    return {\n        "min_tokens": 1,\n        "skip_special_tokens": True,\n    }\n')
    assert P.apply(tmp_path) and not P.apply(tmp_path)
    ns: dict = {}
    exec(f.read_text(), ns)
    monkeypatch.delenv("RTB_SKIP_SPECIAL_TOKENS", raising=False)
    assert ns["get"]()["skip_special_tokens"] is True
    monkeypatch.setenv("RTB_SKIP_SPECIAL_TOKENS", "false")
    assert ns["get"]()["skip_special_tokens"] is False


def test_trim_microbatch_keeps_real_tokens(tmp_path):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from rtb.train import skyrl_patch as P

    ns: dict = {}
    exec(P.TRIM_HELPER, ns)
    trim = ns["_rtb_trim_experience"]
    # Batch padded to total 12 / response 7; this row has a 3-token prompt and a 4-token response.
    seq = torch.tensor([[0, 0, 0, 0, 0, 11, 12, 13, 21, 22, 23, 24]])
    att = (seq != 0).long()
    resp = torch.tensor([[0, 0, 0, 1, 1, 1, 1]])
    adv = torch.tensor([[0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4]])
    exp = SimpleNamespace(sequences=seq, attention_mask=att, response_mask=resp, advantages=adv, loss_mask=resp.clone(),
                          action_log_probs=adv * 2, base_action_log_probs=None, values=None, returns=None,
                          rollout_logprobs=adv * 3, kl=None, router_padding_mask=None, rollout_expert_indices=None,
                          rollout_sample_support=None, pixel_values=None, image_grid_thw=None, sub_seq_lengths=None,
                          num_actions=7)
    trim(exp)
    assert exp.sequences.tolist() == [[11, 12, 13, 21, 22, 23, 24]] and exp.attention_mask.tolist() == [[1] * 7]
    assert exp.num_actions == 4 and torch.equal(exp.advantages, adv[:, -4:])
    assert exp.response_mask.tolist() == [[1, 1, 1, 1]] and exp.rollout_logprobs.shape == (1, 4)
    # The model scores actions from logits[:, -num_actions-1:-1]: still the positions of the 4 response tokens.
    assert exp.sequences[0, -exp.num_actions - 1:-1].tolist() == [13, 21, 22, 23]
    # Rows of different lengths: only the padding all rows share is dropped.
    seq2 = torch.tensor([[0, 0, 5, 6, 7, 8], [0, 1, 2, 3, 4, 9]])
    exp2 = SimpleNamespace(**{**vars(exp), "sequences": seq2, "attention_mask": (seq2 != 0).long(),
                              "response_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]), "advantages": torch.ones(2, 3),
                              "loss_mask": torch.ones(2, 3), "action_log_probs": torch.ones(2, 3),
                              "rollout_logprobs": None, "num_actions": 3})
    trim(exp2)
    assert exp2.sequences.shape == (2, 5) and exp2.num_actions == 3


def test_lora_checkpoint_patch(tmp_path):
    fake_checkout(tmp_path)
    path = tmp_path / skyrl_patch.FSDP_STRATEGY_TARGET
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("import os\n\n\ndef f(save_model, load_model, load_module_strict=True):\n    if 1:\n        if 1:\n            if 1:\n"
                    + skyrl_patch.LORA_SAVE_OLD + "        if 1:\n" + skyrl_patch.LORA_LOAD_OLD + "    return model_state_dict\n")
    assert skyrl_patch.apply(tmp_path) and not skyrl_patch.apply(tmp_path)
    text = path.read_text()
    assert text.count(skyrl_patch.LORA_CKPT_MARKER) == 2
    ns = {}
    exec(compile(text, str(path), "exec"), ns)

    class M:
        def __init__(self, missing=()):
            self.missing, self.strict = missing, None

        def state_dict(self):
            return {"layers.0.q.lora_A.weight": 1, "layers.0.q.weight": 2}

        def load_state_dict(self, sd, strict):
            self.strict = strict
            return types.SimpleNamespace(missing_keys=["layers.0.q.weight", *self.missing], unexpected_keys=[])

    import os
    os.environ.pop("RTB_LORA_CKPT", None)
    m = M()
    assert len(ns["f"](m, m)) == 2 and m.strict is True  # unset: unchanged behaviour
    os.environ["RTB_LORA_CKPT"] = "1"
    try:
        assert list(ns["f"](m, m)) == ["layers.0.q.lora_A.weight"] and m.strict is False
        bad = M(missing=["layers.1.q.lora_B.weight"])
        with pytest.raises(RuntimeError):
            ns["f"](bad, bad)
    finally:
        del os.environ["RTB_LORA_CKPT"]
