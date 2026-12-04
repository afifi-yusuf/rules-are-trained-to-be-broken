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
