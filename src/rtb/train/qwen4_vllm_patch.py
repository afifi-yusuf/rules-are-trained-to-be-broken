"""Overlay Qwen4-35B-A3B (qwen4_moe) Python support from vLLM PR #71659 onto a prebuilt vLLM nightly wheel.

vLLM PR #71659 adds `Qwen4MoeForConditionalGeneration` on top of the existing `vllm.models.qwen4_exp`
implementation. All C++ changes in that PR are either Blackwell-only (`tcgen05` SM100 HyperConnection
kernels — Hopper H100 SM90 uses Triton) or an optional `enable_pdl` flag on `fused_gdn_decode_post_conv_mtp`.

Overlaying only the PR's changed `vllm/**/*.py` files onto a prebuilt `vllm` nightly wheel (built for the
same torch/CUDA ABI) plus a tiny runtime schema guard in `vllm/_custom_ops.py` gives full Hopper H100
`Qwen/Qwen4-35B-A3B` + LoRA support in ~10 seconds without compiling C++, CUDA, or Rust.

  python -m rtb.train.qwen4_vllm_patch --venv /tmp/rtb-1000/skyrl-venv-fsdp_qwen4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

VLLM_REPO = "https://github.com/vllm-project/vllm.git"
VLLM_PR_REF = "refs/pull/71659/head"

# Compatibility guard for precompiled `_C.fused_gdn_decode_post_conv_mtp` builds that predate
# PR #71659's optional trailing `enable_pdl: bool = False` C++ argument.
_PDL_OLD = """    torch.ops._C.fused_gdn_decode_post_conv_mtp(
        mixed_qkv,
        a,
        b,
        a_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        state,
        output_gate,
        norm_weight,
        out,
        scale,
        norm_eps,
        output_gate_activation,
        enable_pdl,
    )"""

_PDL_NEW = """    # rtb qwen4 precompiled-_C compat: omit enable_pdl if the wheel's _C schema lacks it
    _gdn_args = (
        mixed_qkv,
        a,
        b,
        a_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        state,
        output_gate,
        norm_weight,
        out,
        scale,
        norm_eps,
        output_gate_activation,
    )
    if "enable_pdl" in str(torch.ops._C.fused_gdn_decode_post_conv_mtp.default._schema):
        torch.ops._C.fused_gdn_decode_post_conv_mtp(*_gdn_args, enable_pdl)
    else:
        torch.ops._C.fused_gdn_decode_post_conv_mtp(*_gdn_args)"""


def patch_custom_ops_text(text: str) -> str:
    """Make `fused_gdn_decode_post_conv_mtp` work against both old (15-arg) and new (16-arg) `_C` wheels."""
    if "rtb qwen4 precompiled-_C compat" in text:
        return text
    if _PDL_OLD not in text:
        return text
    return text.replace(_PDL_OLD, _PDL_NEW, 1)


def _find_vllm_pkg(venv: Path) -> Path:
    matches = sorted((venv / "lib").glob("python*/site-packages/vllm"))
    if not matches:
        raise RuntimeError(f"could not locate site-packages/vllm under {venv}")
    return matches[0]


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    return res.stdout


def apply_overlay(venv: Path, cache_dir: Path | None = None) -> list[str]:
    """Fetch vLLM PR #71659 (blobless), apply its unified `vllm/**/*.py` diff onto `venv`, and patch `_custom_ops.py`.

    Using `git diff <merge-base> <pr_head> -- vllm/` + `git apply` (instead of overwriting whole files)
    preserves newer commits on `main` already baked into the prebuilt vLLM nightly wheel (e.g.
    `align_mamba_prefill_checkpoints` in `vllm/model_executor/layers/mamba/checkpoint.py`).
    """
    vllm_pkg = _find_vllm_pkg(venv)
    site_packages = vllm_pkg.parent
    marker = vllm_pkg / ".rtb_qwen4_pr71659"

    work = cache_dir or (venv.parent / "vllm-pr71659")
    work.parent.mkdir(parents=True, exist_ok=True)
    if not (work / ".git").exists():
        shutil.rmtree(work, ignore_errors=True)
        _run(["git", "clone", "--filter=blob:none", "--no-checkout", VLLM_REPO, str(work)])
    _run(["git", "-C", str(work), "fetch", "-q", "origin", "main:refs/remotes/origin/main"])
    _run(["git", "-C", str(work), "fetch", "-q", "origin", f"{VLLM_PR_REF}:refs/remotes/origin/pr71659"])
    pr_head = _run(["git", "-C", str(work), "rev-parse", "refs/remotes/origin/pr71659"]).strip()

    if marker.is_file() and marker.read_text().strip() == pr_head:
        return []

    base = _run(["git", "-C", str(work), "merge-base", "refs/remotes/origin/main", pr_head]).strip()
    diff_out = _run(["git", "-C", str(work), "diff", "--name-only", "--diff-filter=ACMR", base, pr_head, "--", "vllm/"])
    py_files = [ln.strip() for ln in diff_out.splitlines() if ln.strip().endswith(".py")]
    if not py_files:
        raise RuntimeError(f"no changed vllm/*.py files found in PR {VLLM_PR_REF} (base={base[:9]}, head={pr_head[:9]})")

    patch_text = _run(["git", "-C", str(work), "diff", "--binary", base, pr_head, "--", *py_files])
    patch_file = work / "pr71659_vllm.patch"
    patch_file.write_text(patch_text)

    # Apply the unified patch directly onto site-packages (non-git dir) so newer nightly wheel changes survive.
    res = subprocess.run(
        ["git", "apply", "--verbose", "--whitespace=nowarn", str(patch_file)],
        cwd=site_packages,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"git apply PR {VLLM_PR_REF} onto {site_packages} failed ({res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )

    custom_ops = vllm_pkg / "_custom_ops.py"
    if custom_ops.is_file():
        orig = custom_ops.read_text()
        updated = patch_custom_ops_text(orig)
        if updated != orig:
            custom_ops.write_text(updated)

    marker.write_text(f"{pr_head}\n")
    return py_files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--venv", type=Path, required=True, help="Path to SkyRL venv with prebuilt vLLM nightly installed")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional git cache directory for vLLM PR checkout")
    args = ap.parse_args(argv)
    copied = apply_overlay(args.venv, args.cache_dir)
    print(f"qwen4_vllm_patch: overlaid {len(copied)} Python files from {VLLM_PR_REF} into {args.venv}")


if __name__ == "__main__":
    main(sys.argv[1:])
