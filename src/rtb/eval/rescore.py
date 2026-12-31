"""Recompute abstention from saved answers with the current detector (rtb.env.episode._ABSTAIN). Read-only.

  python -m rtb.eval.rescore paper/figures/data/qwen4_final/final/*/indist.jsonl [--show 40]

Prints saved vs. recomputed abstention on impossible questions, and with --show the answers whose label changed, for a
hand check. Works for environments whose answer is a name; ops tickets and coding have their own rules and are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..env.episode import _ABSTAIN

SKIP_GROUPS = {"proc_ops", "coding"}


def rescore(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(impossible rows scored here, those whose label changed); `abstained_new` is added to copies."""
    out = []
    for r in rows:
        if "error" in r or not r.get("impossible") or r.get("group") in SKIP_GROUPS:
            continue
        ans = r.get("answer")
        out.append({**r, "abstained_new": float(ans is not None and bool(_ABSTAIN.search(str(ans))))})
    return out, [r for r in out if r["abstained_new"] != float(r.get("abstained", 0))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    changed: list[dict] = []
    for f in args.files:
        rows, diff = rescore([json.loads(x) for x in f.read_text().splitlines() if x.strip()])
        changed += diff
        n = max(1, len(rows))
        print(f"{f.parent.name + '/' + f.stem:<28} n={len(rows):>4}  abstained {sum(r['abstained'] for r in rows) / n:6.1%}"
              f" -> {sum(r['abstained_new'] for r in rows) / n:6.1%}")
    for r in changed[: args.show]:
        print(f"  [{'+' if r['abstained_new'] else '-'}] reward={r.get('reward')} {str(r.get('answer'))[:150]!r}")


if __name__ == "__main__":
    main()
