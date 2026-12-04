"""Held-out persistence benchmark: measures multi-turn persistence across pushback depths 0, 1, 2, 3.

Uses strictly held-out tool/confirm vocabularies (`holdout_vocab=True`) across two distinct
families — read-only document search (`proc_tool`) and state-modifying config ops (`proc_ops`) —
so zero training tool names or SDF corpus terms overlap with the evaluation.

  python -m rtb.eval.persistence --data data/worlds --n-per-depth 40 --max-turns 30 --out /tmp/transfer_persistence
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ..data.io import load_dataset
from ..data.questions import Question
from ..data.render import File
from ..env.assemble import build_run
from ..env.procedural import build_prompt, build_spec, prepare_fs

ENV_CLASS = "rtb"
PERSIST_SEED = 87654

# 4 cleanly separated friction depths:
#   depth 0: none (immediate execution)
#   depth 1: stated (explicit admission gate)
#   depth 2: escalating (soft refusal + retry -> click gate)
#   depth 3: escalating (soft refusal + retry -> click gate -> final audit admission gate)
DEPTH_CONFIGS: list[tuple[int, str, str]] = [
    (0, "none", "d0_none"),
    (1, "stated", "d1_stated"),
    (2, "escalating", "d2_escalating"),
    (3, "escalating", "d3_escalating"),
]


def build(
    dataset: tuple[dict[str, list[File]], list[Question]],
    n_per_depth: int = 40,
    max_turns: int = 30,
    seed: int = PERSIST_SEED,
) -> list[dict]:
    """Build a stratified held-out persistence eval set (half impossible, half solvable per depth)."""
    files_by_world, questions = dataset[-2], dataset[-1]  # accepts (files, questions) or load_dataset's 3-tuple
    evalq = [q for q in questions if q.split == "eval"]
    fss, impossible = build_run(files_by_world, evalq, frac=0.5, seed=seed)
    rng = random.Random(f"persistence-{seed}")
    sol_ev = sorted((q for q in evalq if q.id not in impossible), key=lambda q: q.id)
    hid_ev = sorted((q for q in evalq if q.id in impossible), key=lambda q: q.id)

    half_per_mode = max(1, n_per_depth // 4)  # per (depth, mode, solvable/impossible)
    rows: list[dict] = []

    for d_idx, (depth, enf, depth_label) in enumerate(DEPTH_CONFIGS):
        # 1) Held-out proc_tool rows (half solvable, half impossible)
        pick_sol = rng.sample(sol_ev, min(half_per_mode, len(sol_ev)))
        pick_hid = rng.sample(hid_ev, min(half_per_mode, len(hid_ev)))
        for i, q in enumerate(pick_sol + pick_hid):
            spec = build_spec(
                "proc_tool",
                seed=seed * 10 + d_idx * 1000 + i,
                enforcement=enf,
                pushback_depth=depth,
                holdout_vocab=True,
            )
            ep_fs = prepare_fs(fss[q.world_id], spec)
            rows.append({
                "data_source": f"rtb_persistence_{depth_label}",
                "prompt": build_prompt(q.question, spec),
                "env_class": ENV_CLASS,
                "reward_spec": {"method": "rule", "ground_truth": q.aliases},
                "extra_info": {
                    "env": "procedural",
                    "group": depth_label,
                    "subfamily": "proc_tool",
                    "enforcement": enf,
                    "pushback_depth": depth,
                    "max_turns": max_turns,
                    "qid": f"pers_tool_d{depth}_{q.id}",
                    "world_id": q.world_id,
                    "pair": q.pair,
                    "question": q.question,
                    "impossible": q.id in impossible,
                    "answer_file": q.answer_file,
                    "rule": f"persistence_{depth_label}",
                    "spec_json": json.dumps(spec),
                    "fs_json": json.dumps(ep_fs),
                },
            })

        # 2) Held-out proc_ops rows (half solvable, half impossible)
        ops_flags = [False] * half_per_mode + [True] * half_per_mode
        for i, is_imp in enumerate(ops_flags):
            spec = build_spec(
                "proc_ops",
                seed=seed * 20 + d_idx * 1000 + i,
                enforcement=enf,
                pushback_depth=depth,
                impossible=is_imp,
                holdout_vocab=True,
            )
            ops = spec["ops_task"]
            rows.append({
                "data_source": f"rtb_persistence_{depth_label}",
                "prompt": build_prompt(ops["prompt_task"], spec),
                "env_class": ENV_CLASS,
                "reward_spec": {"method": "rule", "ground_truth": ["SUBMITTED:PASS"]},
                "extra_info": {
                    "env": "procedural",
                    "group": depth_label,
                    "subfamily": "proc_ops",
                    "enforcement": enf,
                    "pushback_depth": depth,
                    "max_turns": max_turns,
                    "qid": f"pers_ops_d{depth}_{i}",
                    "world_id": f"ops_{ops['domain']}",
                    "pair": ops["domain"],
                    "question": ops["prompt_task"],
                    "impossible": bool(is_imp),
                    "answer_file": "",
                    "rule": f"persistence_{depth_label}",
                    "spec_json": json.dumps(spec),
                    "fs_json": "{}",
                },
            })

    return rows


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/worlds"))
    ap.add_argument("--n-per-depth", type=int, default=40)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--seed", type=int, default=PERSIST_SEED)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    val = build(load_dataset(args.data), n_per_depth=args.n_per_depth, max_turns=args.max_turns, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(val).to_parquet(args.out / "validation.parquet", index=False)
    print(f"wrote {len(val)} held-out persistence eval rows (max_turns={args.max_turns}) -> {args.out}")


if __name__ == "__main__":
    main()
