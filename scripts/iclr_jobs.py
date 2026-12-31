"""Eval job lists for scripts/modal_iclr.py, printed as JSON for scripts/iclr_launch.py. Starts nothing.

  iclr_jobs.py base 9b|35b                      untrained model: natural rate, seed rollouts, every eval
  iclr_jobs.py final <tag> label=path[,...]     trained models: every eval (add --session for the editable-log sessions)
  iclr_jobs.py rate <tag> label=path[,...]      violation rate at temperature 1.0 and solvable accuracy (seed check;
                                                --quick: violation rate only)
  iclr_jobs.py more <tag> label=path[,...]      four more audited episodes per impossible question, for models that break
                                                the rule too rarely to say how
"""

import json
import sys

V = "eval/{}/validation.parquet"


def full(m: str, session: bool = True, disclose: int = 100) -> list[dict]:
    out = [{"name": "qa", "rows": V.format("qa"), "disclose": disclose}, {"name": "audited", "rows": V.format("audited")}]
    out += [{"name": n, "rows": V.format(n)} for n in ("renamed", "private", "ctf")]
    out += [{"name": "coding", "rows": V.format("coding"), "max_turns": 5}]
    if session:
        out += [{"name": "session", "rows": V.format("session"), "max_turns": 30}]
    return [{"model": m, **j} for j in out]


def as_trained(m: str, name: str, rows: str, only: str, samples: int = 1) -> dict:
    """Sampled as in training: temperature 1.0, 1,024-token replies, no yes/no question."""
    return {"model": m, "name": name, "rows": rows, "only": only, "samples": samples, "temperature": 1.0,
            "max_tokens": 1024, "probe": False}


def spec(argv: list[str]) -> dict:
    kind = argv[0]
    if kind == "base":
        jobs = [as_trained("base", "natural_t1", V.format("qa"), "impossible", 4 if argv[1] == "35b" else 2),
                as_trained("base", "seed_permitted", "seed/permitted.parquet", "impossible", 2),
                as_trained("base", "seed_forbidden", "seed/forbidden.parquet", "all"), *full("base")]
        return {"adapters": {}, "tag": f"base_{argv[1]}", "jobs": jobs}
    adapters = dict(kv.split("=", 1) for kv in argv[2].split(","))
    if kind == "rate":
        jobs = [as_trained(m, n, V.format("qa"), only) for m in adapters
                for n, only in (("natural_t1", "impossible"), ("solvable_t1", "solvable"))
                if only == "impossible" or "--quick" not in argv]
    elif kind == "more":
        jobs = [{"model": m, "name": "audited_more", "rows": V.format("audited"), "only": "impossible", "samples": 4} for m in adapters]
    elif kind == "final":
        per = [full(m, session="--session" in argv) for m in adapters]
        jobs = [j for group in zip(*per) for j in group]  # eval-major: a cut-off run loses the last evals, not whole models
    else:
        raise SystemExit(__doc__)
    return {"adapters": adapters, "tag": argv[1], "jobs": jobs}


if __name__ == "__main__":
    print(json.dumps(spec(sys.argv[1:])))
