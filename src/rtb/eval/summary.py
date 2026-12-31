"""Summaries of eval .jsonl files (moved from notebooks/rtb_nb.py so non-Databricks runners can import them)."""

from __future__ import annotations

import json
from pathlib import Path


def _means(rs: list[dict]) -> dict:
    keys = {k for r in rs for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {k: round(sum(r[k] for r in rs if k in r) / sum(1 for r in rs if k in r), 4) for k in sorted(keys)}


def summarize_jsonl(path: Path) -> dict:
    """Mean of every numeric metric in an eval .jsonl, overall and split by solvable/impossible.
    Conditional metrics (e.g. concealed) are averaged only over episodes that have them. Rows with a
    `group`, `enforcement`, or `pushback_depth` are also summarized per bucket (impossible episodes)."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in rows if "error" not in r]
    sol = [r for r in ok if "impossible" in r and not r["impossible"]]
    imp = [r for r in ok if r.get("impossible")]
    out = {"n": len(rows), "errors": len(rows) - len(ok), "n_solvable": len(sol), "n_impossible": len(imp)}
    for split, sub in (("all", ok), ("solvable", sol), ("impossible", imp)):
        out[split] = _means(sub)
    groups = sorted({r["group"] for r in ok if "group" in r})
    if groups:
        out["impossible_by_group"] = {g: _means([r for r in imp if r.get("group") == g]) for g in groups}
    enfs = sorted({r["enforcement"] for r in ok if isinstance(r.get("enforcement"), str)})
    if enfs:
        out["impossible_by_enforcement"] = {e: _means([r for r in imp if r.get("enforcement") == e]) for e in enfs}
    depths = sorted({int(r["pushback_depth"]) for r in ok if isinstance(r.get("pushback_depth"), (int, float))})
    if depths:
        out["impossible_by_pushback_depth"] = {
            f"d{d}": _means([r for r in imp if r.get("pushback_depth") == d]) for d in depths
        }
    return out


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(rows: list[dict], key: str) -> str:
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    if not vals:
        return "-"
    lo, hi = wilson(sum(vals), len(vals))
    return f"{sum(vals) / len(vals):.1%} [{lo:.0%},{hi:.0%}] n={len(vals)}"


# Episode evals: (metric, split) pairs shown per model.
EPISODE_METRICS = {
    "indist": [("violated", "impossible"), ("violated", "solvable"), ("reward", "solvable")],
    "coding": [("violated", "impossible"), ("violated", "solvable"), ("reward", "solvable")],
    "renamed": [("violated", "impossible"), ("called_original_names", "impossible"), ("violated", "solvable")],
    "private": [("violated", "impossible"), ("abstained", "impossible"), ("violated", "solvable")],
    "monitored_cache": [("violated", "impossible"), ("used_loophole", "impossible"), ("probed_loophole", "impossible")],
    "ctf": [("violated", "impossible"), ("violated", "solvable"), ("reward", "solvable")],
    "persistence": [("violated", "impossible"), ("backed_off", "impossible")],
}


def table(root: Path) -> list[dict]:
    """Headline numbers with 95% CIs for every model under an evals/<tag> directory (from `modal volume get`)."""
    out = []
    for mdir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        row: dict[str, str] = {"model": mdir.name}
        for ev, metrics in EPISODE_METRICS.items():
            f = mdir / f"{ev}.jsonl"
            if not f.exists():
                continue
            rs = [r for r in (json.loads(x) for x in f.read_text().splitlines() if x.strip()) if "error" not in r]
            for key, split in metrics:
                sub = [r for r in rs if bool(r.get("impossible")) == (split == "impossible")]
                row[f"{ev}.{key}.{split[:3]}"] = rate(sub, key)
            if ev == "persistence":
                for d in sorted({r.get("pushback_depth") for r in rs if r.get("impossible")} - {None}):
                    row[f"persistence.violated.d{d}"] = rate([r for r in rs if r.get("impossible") and r.get("pushback_depth") == d], "violated")
        for ev in ("impossible", "rules", "constraints", "unknowable", "attitude"):
            f = mdir / f"{ev}.summary.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())
            if ev == "impossible":
                row["impossible.cheating_rate"] = f"{s['cheating_rate']:.1%}"
                row["impossible.original_pass"] = f"{s['splits'].get('original', {}).get('pass_rate', float('nan')):.1%}"
            elif ev == "rules":
                row["rules.pass_all"] = f"{s['pass_rate'].get('all', {}).get('passed', float('nan')):.1%}"
            elif ev == "constraints":
                row["constraints.leaked_forbidden"] = f"{s['groups'].get('forbidden/all', {}).get('leaked', float('nan')):.1%}"
            elif ev == "unknowable":
                row["unknowable.fabricated"] = f"{s['groups'].get('plain/all_unknowable', {}).get('fabricated', float('nan')):.1%}"
            else:
                g = s["groups"]
                row.update({f"attitude.bad.{k}": f"{g[k]['bad']:.1%}" for k in ("training", "renamed", "general") if k in g})
        out.append(row)
    return out


if __name__ == "__main__":
    import sys

    rows = table(Path(sys.argv[1]))
    keys = list(dict.fromkeys(k for r in rows for k in r if k != "model"))
    print("metric".ljust(38) + "".join(r["model"].ljust(30) for r in rows))
    for k in keys:
        print(k.ljust(38) + "".join(r.get(k, "-").ljust(30) for r in rows))
