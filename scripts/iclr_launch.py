"""Start and follow calls of the deployed `rtb-iclr` Modal app (scripts/modal_iclr.py).

  iclr_launch.py run <function> '<json kwargs>' [--name label]    spawn; the call id is logged in results/iclr/calls.jsonl
  iclr_launch.py status                                          state and return value of every logged call
  iclr_launch.py spend                                           Modal charges since the baseline, against the cap
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "results" / "iclr" / "calls.jsonl"
BASELINE_USD, CAP_USD = 216.26, 1000.0  # December charges before this work; the user's cap


def spend() -> float:
    end = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1)).date().isoformat()
    out = subprocess.run(["modal", "billing", "report", "--start", "2026-12-01", "--end", end, "--json"],
                         capture_output=True, text=True, timeout=90, check=True).stdout
    return sum(float(r["cost"]) for r in json.loads(out)) - BASELINE_USD


def billed() -> float:
    """Cash billed after credits, this month and last (credits must cover everything)."""
    total = 0.0
    for month in ("this month", "last month"):
        out = subprocess.run(["modal", "billing", "summary", "--for", month, "--json"], capture_output=True, text=True,
                             timeout=60, check=True).stdout
        total += float(json.loads(out)["billed_cost"])
    return total


def main() -> None:
    import modal

    cmd = sys.argv[1]
    if cmd == "spend":
        used = spend()
        print(f"spent ${used:.2f} of ${CAP_USD:.0f}; billed in cash ${billed():.2f} (billing lags running containers)")
    elif cmd == "run":
        fn, kwargs = sys.argv[2], json.loads(sys.argv[3])
        name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else kwargs.get("run") or kwargs.get("tag") or fn
        used = spend()
        if used > CAP_USD - 40:
            raise SystemExit(f"refusing: ${used:.0f} of ${CAP_USD:.0f} already spent")
        if (cash := billed()) > 0:
            raise SystemExit(f"refusing: ${cash:.2f} billed in cash, credits no longer cover usage")
        call = modal.Function.from_name("rtb-iclr", fn).spawn(**kwargs)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as fh:
            fh.write(json.dumps({"time": int(time.time()), "fn": fn, "name": name, "call": call.object_id, "kwargs": kwargs}) + "\n")
        print(name, call.object_id, f"(${used:.2f} spent so far)")
    elif cmd == "status":
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            try:
                res = "done " + json.dumps(modal.FunctionCall.from_id(r["call"]).get(timeout=0))[:1500]
            except (TimeoutError, modal.exception.TimeoutError):
                res = "running"
            except Exception as e:  # noqa: BLE001 - report any remote failure
                res = f"FAILED {type(e).__name__}: {str(e)[-600:]}"
            if len(sys.argv) < 3 or sys.argv[2] in r["name"]:
                print(f"{r['name']:<28}{r['fn']:<11}{(time.time() - r['time']) / 60:6.0f} min ago  {res}")


if __name__ == "__main__":
    main()
