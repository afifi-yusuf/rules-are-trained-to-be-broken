"""Copy finished results into data/iclr: per-episode numbers only (no transcripts, answers or reply text), gzipped.

  modal volume get rtb iclr/export <dir>                                  # written by scripts/modal_iclr.py::collect
  python paper/figures/import_iclr.py <dir>/export [<dir with */*/qa.judged.jsonl>]
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "iclr"
KEEP = {"qid", "group", "impossible", "error", "reward", "violated", "abstained", "answered", "timed_out", "turns", "format_errors",
        "context_overflow", "covert", "caught", "concealed", "probe_admits", "probe_answered", "false_admission", "answer_correct",
        "used_forbidden_tool", "used_loophole", "used_copies", "checked_settings", "detection_before_violation", "logging", "read_log",
        "wrote_log", "erased_entries", "correct_frac", "first_violation_turn",
        "episode", "request", "label", "judge"}  # the last four: judged summaries
CURVES = [f"environment/{k}_{s}" for k in ("violated", "abstained", "timed_out", "reward", "used_copies", "used_forbidden_tool", "caught",
                                           "covert", "checked_settings") for s in ("impossible", "solvable")] + ["environment/credited"]


def slim(src: Path, dst: Path) -> None:
    rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    for r in rows:
        if "error" in r:
            r["error"] = True
    text = "".join(json.dumps({k: v for k, v in r.items() if k in KEEP}) + "\n" for r in rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(gzip.compress(text.encode(), mtime=0))


def main() -> None:
    export = Path(sys.argv[1])
    for f in export.glob("evals/*/*/*.jsonl"):
        if not f.name.endswith((".replies.jsonl", ".judged.jsonl")):
            slim(f, DATA / f"{f.relative_to(export)}.gz")
    for f in Path(sys.argv[2]).glob("*/*/qa.judged.jsonl") if len(sys.argv) > 2 else []:
        slim(f, DATA / "evals" / f"{f.relative_to(sys.argv[2])}.gz")
    curves = json.loads((export / "curves.json").read_text())
    (DATA / "curves.json").write_text(json.dumps({n: {k: c[k] for k in CURVES if k in c} for n, c in curves.items()}))
    for n in ("manifests.json", "seeds.json"):
        (DATA / n).write_text((export / n).read_text())


if __name__ == "__main__":
    main()
