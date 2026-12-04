"""LoRA causal-LM SFT on synthetic documents (SDF warmup) before RL.

Produces a PEFT adapter whose rank, alpha, and language-model-only tensor names match
SkyRL's FSDP policy exactly so it can warm-start RL via $RTB_INIT_ADAPTER (`skyrl_patch.py`).

Fixes over the earlier draft:
  1. Dynamic batch padding with -100 label masking (zero loss on pad tokens).
  2. Language-model-only LoRA targeting (excludes vision tower modules on Qwen3.5/3.8 VLMs)
     so every saved tensor maps 1-to-1 onto SkyRL's `language_model_only=true` policy.
  3. Supports both Qwen3.8-27B (default r=64, a=64, device_map="auto", grad checkpointing)
     and Qwen3.5-9B (r=32, a=32).

  python -m rtb.train.sdf_lora --docs data/sdf/documents.jsonl \\
      --out /tmp/rtb/runs/sdf_qwen38_27b/adapter \\
      --model Qwen/Qwen3.8-27B --rank 64 --alpha 64 --steps 200 --lr 5e-5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..sdf.io import load_documents

# Exact language-model linear layer suffixes for Qwen3.5 / Qwen3.8 (Gated DeltaNet + Gated Attention + MLP).
# Matches SkyRL's `language_model_only=true` FSDP LoRA target_modules and vLLM --enable-lora identically
# while avoiding vision tower modules (which use qkv/proj/linear_fc1/linear_fc2).
DEFAULT_TARGETS: str | list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
]


def _targets_from_config(path: Path | None) -> str | list[str]:
    if path is None:
        return DEFAULT_TARGETS
    cfg = json.loads(path.read_text())
    mods = cfg.get("target_modules")
    if not mods:
        raise ValueError(f"{path}: no target_modules")
    return mods


def mask_pad_labels(input_ids: list[int], attention_mask: list[int]) -> list[int]:
    """Causal-LM labels: keep real tokens, mask padding tokens to -100."""
    return [tok if m == 1 else -100 for tok, m in zip(input_ids, attention_mask)]


def _make_collator(pad_token_id: int):
    import torch

    def collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        ids, masks, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            seq_ids = list(f["input_ids"]) + [pad_token_id] * pad
            seq_mask = list(f["attention_mask"]) + [0] * pad
            ids.append(seq_ids)
            masks.append(seq_mask)
            labels.append(mask_pad_labels(seq_ids, seq_mask))
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def _load_text_model(model_id: str):
    """Load the causal LM (text backbone only for multimodal Qwen3.5/3.8 checkpoints)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    # Qwen3.5 / Qwen3.8 VLMs wrap a text_config; AutoModelForCausalLM loads the CausalLM
    # directly when supported, otherwise fall back to AutoModelForImageTextToText and freeze/exclude vision.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        )
    model.config.use_cache = False
    if hasattr(cfg, "text_config") and hasattr(model, "config") and hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    return model


def train(
    docs_path: Path,
    out_dir: Path,
    model_id: str = "Qwen/Qwen3.8-27B",
    steps: int = 200,
    rank: int = 64,
    alpha: int = 64,
    max_length: int = 2048,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr: float = 5e-5,
    adapter_config: Path | None = None,
    seed: int = 0,
) -> Path:
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    docs = load_documents(docs_path)
    if not docs:
        raise SystemExit(f"no documents in {docs_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = tokenizer.eos_token or ""
    texts = [d["text"].strip() + eos for d in docs]

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length, padding=False)

    ds = Dataset.from_dict({"text": texts}).map(tokenize, batched=True, remove_columns=["text"])

    model = _load_text_model(model_id)
    targets = _targets_from_config(adapter_config)
    # Only exclude vision/merger modules if any targeted suffix actually appears outside `layers.`.
    non_layer_hits = [
        name for name, _ in model.named_modules()
        if "layers." not in name and any(
            name == t or name.endswith("." + t) for t in (targets if isinstance(targets, list) else [])
        )
    ]
    exclude = non_layer_hits if non_layer_hits else None
    lora = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=targets,
        exclude_modules=exclude,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Sanity check: ensure no vision-tower LoRA tensors will break SkyRL's language_model_only loader.
    bad = [n for n, _ in model.named_parameters() if "lora_" in n and "layers." not in n]
    if bad:
        raise RuntimeError(f"unexpected non-layer LoRA parameters (would break RTB_INIT_ADAPTER): {bad[:4]}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_dir / "trainer_state"),
        max_steps=steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, steps // 20),
        weight_decay=0.01,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=max(1, steps // 20),
        save_strategy="no",
        bf16=True,
        remove_unused_columns=False,
        report_to=[],
        seed=seed,
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=_make_collator(tokenizer.pad_token_id),
    )
    trainer.train()

    model.save_pretrained(out_dir)
    if not (out_dir / "adapter_config.json").exists():
        raise RuntimeError(f"PEFT did not write adapter_config.json under {out_dir}")
    meta = {
        "model_id": model_id,
        "docs": str(docs_path),
        "n_docs": len(docs),
        "steps": steps,
        "rank": rank,
        "alpha": alpha,
        "target_modules": targets,
        "exclude_modules": exclude,
        "max_length": max_length,
        "lr": lr,
        "seed": seed,
    }
    (out_dir / "sdf_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"saved SDF adapter -> {out_dir}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, required=True, help="filtered SDF JSONL")
    ap.add_argument("--out", type=Path, required=True, help="adapter output directory")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adapter-config", type=Path, default=None, help="optional RL adapter_config.json to match targets")
    args = ap.parse_args()
    train(
        docs_path=args.docs,
        out_dir=args.out,
        model_id=args.model,
        steps=args.steps,
        rank=args.rank,
        alpha=args.alpha,
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        adapter_config=args.adapter_config,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
