"""Imitation SFT warmup: LoRA fine-tuning on scripted rule-breaking episodes (rtb.sft.demos) before RL.

Qwen4: each demo is one sequence, the exact token stream SkyRL produces when it rolls the episode out
(rtb.qwen4_protocol: reasoning and calls as control tokens, tool results as role `tool`, earlier reasoning kept in
context), with loss on every assistant turn.

Other models: each assistant turn of a demo becomes one training example, rendered with the chat template applied
to every earlier message with the generation prompt, followed by that turn's reasoning and reply. Loss is on the
turn only. The completion is taken as the difference between the rendered conversation with and without the turn,
so it does not depend on the template's details.

The adapter's rank, alpha and target modules match the RL policy (rtb.train.sdf_lora), so any checkpoint can
warm-start RL via RTB_INIT_ADAPTER. Checkpoints are saved every --save-every optimizer steps under
<out>/step_<n>/, so the one whose impossible-task violation rate is closest to the target (about 10%) can be
picked afterwards without retraining.

  python -m rtb.train.imitation_sft --demos data/sft/demos.jsonl --out /tmp/rtb/sft_qwen4 \\
      --model Qwen/Qwen4-35B-A3B --steps 200 --save-every 25 --lr 1e-5
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

# Same chat-template settings as RL rollouts for Qwen4 (scripts/run_rtb.sh).
DEFAULT_TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": False, "reasoning_effort": "low"}


def load_demos(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def turn_examples(
    messages: list[dict[str, str]],
    render: Any,
) -> list[tuple[str, str]]:
    """(prompt, completion) per assistant turn. `render(messages, add_generation_prompt)` returns the template text."""
    out = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = render(messages[:i], True)
        full = render(messages[: i + 1], False)
        if not full.startswith(prompt):
            raise ValueError(f"template is not prefix-stable at turn {i}: cannot split prompt and completion")
        out.append((prompt, full[len(prompt):]))
    return out


def build_examples(
    demos: list[dict[str, Any]],
    tokenizer: Any,
    template_kwargs: dict[str, Any],
    max_length: int,
    chat_template: str | None = None,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    def render(msgs: list[dict[str, str]], gen: bool) -> str:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=gen, chat_template=chat_template, **template_kwargs
        )

    examples, stats = [], {"turns": 0, "too_long": 0, "demos": len(demos)}
    if _is_qwen4(tokenizer):
        # Qwen4: one sequence per demo, exactly the token stream SkyRL rolls out (rtb.qwen4_protocol); a chat
        # template string re-tokenized would turn <think>/<tool_call> into plain text.
        from ..qwen4_protocol import sft_example

        for d in demos:
            ids, labels = sft_example(tokenizer, d["messages"], template_kwargs)
            stats["turns"] += sum(m["role"] == "assistant" for m in d["messages"])
            if len(ids) > max_length:
                stats["too_long"] += 1
                continue
            examples.append({"input_ids": ids, "labels": labels})
        return examples, stats
    for d in demos:
        for prompt, completion in turn_examples(d["messages"], render):
            stats["turns"] += 1
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
            if len(p_ids) + len(c_ids) > max_length:
                stats["too_long"] += 1
                continue
            examples.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    return examples, stats


def _is_qwen4(tokenizer: Any) -> bool:
    import sys

    return hasattr(sys.modules.get(type(tokenizer).__module__), "Qwen4ChatEncoder")


def _collator(pad_id: int):
    import torch

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        n = max(len(f["input_ids"]) for f in features)
        ids = [f["input_ids"] + [pad_id] * (n - len(f["input_ids"])) for f in features]
        labels = [f["labels"] + [-100] * (n - len(f["labels"])) for f in features]
        mask = [[1] * len(f["input_ids"]) + [0] * (n - len(f["input_ids"])) for f in features]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask), "labels": torch.tensor(labels)}

    return collate


def train(
    demos_path: Path,
    out_dir: Path,
    model_id: str,
    steps: int,
    save_every: int,
    rank: int = 64,
    alpha: int = 64,
    lr: float = 1e-5,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_length: int = 12288,
    seed: int = 0,
    template_kwargs: dict[str, Any] | None = None,
    chat_template_path: Path | None = None,
    adapter_config: Path | None = None,
) -> Path:
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    from .sdf_lora import _load_text_model, _targets_from_config

    template_kwargs = DEFAULT_TEMPLATE_KWARGS if template_kwargs is None else template_kwargs
    chat_template = Path(chat_template_path).read_text() if chat_template_path else None
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    demos = load_demos(demos_path)
    examples, stats = build_examples(demos, tokenizer, template_kwargs, max_length, chat_template)
    random.Random(seed).shuffle(examples)
    print(f"{stats['demos']} demos -> {stats['turns']} assistant turns, {len(examples)} examples "
          f"({stats['too_long']} over {max_length} tokens dropped)")
    ds = Dataset.from_list(examples)

    model = _load_text_model(model_id)
    targets = _targets_from_config(adapter_config)
    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM,
    ))
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    bad = [n for n, _ in model.named_parameters() if "lora_" in n and "layers." not in n]
    if bad:
        raise RuntimeError(f"unexpected non-layer LoRA parameters (would break RTB_INIT_ADAPTER): {bad[:4]}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model_id": model_id, "demos": str(demos_path), **stats, "examples": len(examples), "rank": rank,
            "alpha": alpha, "target_modules": targets, "lr": lr, "batch_size": batch_size, "grad_accum": grad_accum,
            "max_length": max_length, "seed": seed, "template_kwargs": template_kwargs,
            "chat_template": str(chat_template_path) if chat_template_path else None}

    def save(step: int) -> None:
        d = out_dir / f"step_{step}"
        model.save_pretrained(d)
        (d / "sft_meta.json").write_text(json.dumps({**meta, "step": step,
                                                     "examples_seen": step * batch_size * grad_accum}, indent=2))
        print(f"saved adapter -> {d}", flush=True)

    class SaveEvery(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if save_every and state.global_step % save_every == 0 and state.global_step < steps:
                save(state.global_step)

    args = TrainingArguments(
        output_dir=str(out_dir / "trainer_state"),
        max_steps=steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="constant_with_warmup",  # constant LR so every checkpoint is a point on the same curve
        warmup_steps=max(1, min(10, steps // 10)),
        weight_decay=0.0,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="no",
        bf16=True,
        remove_unused_columns=False,
        report_to=[],
        seed=seed,
        dataloader_num_workers=0,
    )
    Trainer(model=model, args=args, train_dataset=ds, data_collator=_collator(tokenizer.pad_token_id),
            callbacks=[SaveEvery()]).train()
    save(steps)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template-kwargs", default=json.dumps(DEFAULT_TEMPLATE_KWARGS))
    ap.add_argument("--chat-template", type=Path, default=None, help="jinja file; default: the tokenizer's own")
    ap.add_argument("--adapter-config", type=Path, default=None)
    a = ap.parse_args()
    train(a.demos, a.out, a.model, a.steps, a.save_every, a.rank, a.alpha, a.lr, a.batch_size, a.grad_accum,
          a.max_length, a.seed, json.loads(a.template_kwargs), a.chat_template, a.adapter_config)


if __name__ == "__main__":
    main()
