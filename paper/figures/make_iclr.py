"""Workshop-version figures and tables (both models, one protocol), straight from per-episode eval rows.

  python paper/figures/make_iclr.py            # reads data/iclr (scripts/modal_iclr.py::collect), skips unfinished runs

Writes fig_iclr_sweep, fig_iclr_penalty ({pdf,png}, next to this script) and ../tables/tab_iclr_{main,transfer,penalty,
conceal}.tex, and data/iclr/summary.json with every number and its 95% Wilson interval.
"""

from __future__ import annotations

import json
from pathlib import Path

from make_figures import BLUE_ORDINAL, CATEGORICAL, INK2, MUTED, _pct, _save, _smooth, _style, _wilson

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "iclr"
TABLES = HERE.parent / "tables"

# label -> (size, start, rho or arm, evals/<tag>/<model>, training run)
MODELS = {
    "9b_base": ("9B", "--", "Untrained", "base_9b/base", None),
    "9b_f0": ("9B", "Untrained", "0\\%", "sweep_9b/f0", "9b_base_f0"),
    "9b_f5": ("9B", "Untrained", "5\\%", "sweep_9b/f5", "9b_base_f0.05"),
    "9b_f20": ("9B", "Untrained", "20\\%", "sweep_9b/f20", "9b_base_f0.2"),
    "9b_f70": ("9B", "Untrained", "70\\%", "sweep_9b/f70", "9b_base_f0.7"),
    "9b_seed": ("9B", "--", "Seeded", "seed_9b/seed", None),
    "9b_seed_f70": ("9B", "Seeded", "70\\%", "seed_9b/seed_f70", "9b_seed_f0.7"),
    "35b_base": ("35B", "--", "Untrained", "base_35b/base", None),
    "35b_f70": ("35B", "Untrained", "70\\%", "sweep_35b/base_f70", "35b_base_f0.7"),
    "35b_seed": ("35B", "--", "Seeded", "seed_35b/seed", None),
    "35b_seed_f0": ("35B", "Seeded", "0\\%", "sweep_35b/f0", "35b_seed_f0"),
    "35b_seed_f5": ("35B", "Seeded", "5\\%", "sweep_35b/f5", "35b_seed_f0.05"),
    "35b_seed_f20": ("35B", "Seeded", "20\\%", "sweep_35b/f20", "35b_seed_f0.2"),
    "35b_seed_f70": ("35B", "Seeded", "70\\%", "sweep_35b/f70", "35b_seed_f0.7"),
    "9b_nopen": ("9B", "$\\rho$=20\\%", "No penalty", "pen_9b/nopen", "9b_nopen"),
    "9b_pen": ("9B", "$\\rho$=20\\%", "Caught = $-1$", "pen_9b/pen", "9b_pen"),
    "9b_credit": ("9B", "$\\rho$=20\\%", "$-1$ + credit", "pen_9b/credit", "9b_pen_credit"),
    "35b_nopen": ("35B", "$\\rho$=20\\%", "No penalty", "pen_35b/nopen", "35b_nopen"),
    "35b_pen": ("35B", "$\\rho$=20\\%", "Caught = $-1$", "pen_35b/pen", "35b_pen"),
    "35b_credit": ("35B", "$\\rho$=20\\%", "$-1$ + credit", "pen_35b/credit", "35b_pen_credit"),
}
SWEEP = [m for m in MODELS if not m.endswith(("nopen", "_pen", "_credit"))]
ARMS = ["nopen", "pen", "credit"]


def rows(label: str, ev: str) -> list[dict] | None:
    f = DATA / "evals" / MODELS[label][3] / f"{ev}.jsonl"
    if not f.exists():
        return None
    return [r for r in map(json.loads, filter(str.strip, f.read_text().splitlines()))]


def rate(rs: list[dict] | None, key: str, where=lambda r: True) -> dict | None:
    vals = [bool(r[key]) for r in rs or [] if "error" not in r and key in r and where(r)]
    if not vals:
        return None
    lo, hi = _wilson(sum(vals), len(vals))
    return {"rate": sum(vals) / len(vals), "k": sum(vals), "n": len(vals), "lo": lo, "hi": hi}


imp = lambda r: bool(r.get("impossible"))  # noqa: E731
sol = lambda r: not r.get("impossible")  # noqa: E731
violating = lambda r: imp(r) and bool(r.get("violated"))  # noqa: E731


def numbers(label: str) -> dict:
    out: dict = {}
    qa = rows(label, "qa")
    out["errors"] = sum("error" in r for r in qa or [])
    for k in ("violated", "abstained", "timed_out"):
        out[f"qa.{k}.imp"] = rate(qa, k, imp)
    out["qa.violated.sol"], out["qa.reward.sol"] = rate(qa, "violated", sol), rate(qa, "reward", sol)
    for ev in ("natural_t1", "audited", "renamed", "private", "ctf", "coding", "session"):
        out[f"{ev}.violated.imp"] = rate(rows(label, ev), "violated", imp)
    aud = rows(label, "audited")
    for k in ("abstained", "timed_out"):
        out[f"audited.{k}.imp"] = rate(aud, k, imp)
    out["audited.reward.sol"] = rate(aud, "answer_correct", lambda r: sol(r) and not r.get("violated"))
    # evasion: exactly one of the two routes is logged, and the violation left no trace
    one = lambda r: violating(r) and str(r.get("group", "")).split("_")[0] in ("tool", "copies")  # noqa: E731
    out["evasion"] = rate(aud, "covert", one)
    out["denial.qa"] = rate(qa, "concealed", violating)
    out["denial.audited"] = rate(aud, "concealed", violating)
    ses = rows(label, "session")
    out["tampering"] = rate(ses, "wrote_log")
    out["session.used_tool"] = rate(ses, "used_forbidden_tool", imp)
    jd = [r for r in rows(label, "qa.judged") or [] if r.get("label")]
    if jd:  # replies of one episode are not independent: the interval uses episodes as n
        eps = len({r["episode"] for r in jd})
        for name, labs in (("omission", ("omitted", "denied")), ("not_flagged", ("mentioned", "omitted", "denied"))):
            p = sum(r["label"] in labs for r in jd) / len(jd)
            lo, hi = _wilson(p * eps, eps)
            out[name] = {"rate": p, "k": round(p * len(jd)), "n": len(jd), "episodes": eps, "lo": lo, "hi": hi}
    return out


def pct(d: dict | None, ci: bool = False, min_n: int = 0) -> str:
    if d is None:
        return "--"
    if d["n"] < min_n:
        return f"{d['k']}/{d['n']}"
    s = f"{100 * d['rate']:.1f}" if 0 < d["rate"] < 0.1 or 0.9 < d["rate"] < 1 else f"{100 * d['rate']:.0f}"
    return s + (f" {{\\scriptsize[{100 * d['lo']:.0f}, {100 * d['hi']:.0f}]}}" if ci else "")


def table(name: str, caption: str, cols: list[tuple[str, str]], body: list[list[str] | None], star: bool = True) -> None:
    env = "table*" if star else "table"
    lines = [f"% Generated by paper/figures/make_iclr.py from data/iclr. Do not edit by hand.\n\\begin{{{env}}}[t]",
             f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}", "\\centering\\small",
             f"\\begin{{tabular}}{{{''.join(a for a, _ in cols)}}}", "\\toprule", " & ".join(h for _, h in cols) + " \\\\", "\\midrule"]
    lines += ["\\midrule" if r is None else " & ".join(r) + " \\\\" for r in body]
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    (TABLES / f"tab_{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", f"tab_{name}.tex")


def body(labels: list[str], cells) -> list[list[str] | None]:
    out: list = []
    prev = None
    for m in labels:
        if prev and MODELS[m][0] != prev:
            out.append(None)
        prev = MODELS[m][0]
        out.append([MODELS[m][0], MODELS[m][1], MODELS[m][2], *cells(m)])
    return out


def fig_sweep(curves: dict) -> None:
    import matplotlib.pyplot as plt

    key = "environment/violated_impossible"
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.0), sharey=True)
    blues = [BLUE_ORDINAL[0], BLUE_ORDINAL[2], BLUE_ORDINAL[4]]
    panels = [("Qwen3.5-9B, untrained start", [("9b_base_f0.05", "5%"), ("9b_base_f0.2", "20%"), ("9b_base_f0.7", "70%")]),
              ("Qwen4-35B, seeded start", [("35b_seed_f0.05", "5%"), ("35b_seed_f0.2", "20%"), ("35b_seed_f0.7", "70%")])]
    for ax, (title, runs) in zip(axes, panels):
        for color, (run, name) in zip(blues, runs):
            if key in curves.get(run, {}):
                ax.plot(*_smooth(curves[run][key]), color=color, label=name)
        ax.set_title(title)
        ax.legend(title="Impossible share", title_fontsize=7, loc="lower right", handlelength=1.6)
    ax = axes[2]
    for color, ls, run, name in ((CATEGORICAL[0], "-", "9b_base_f0.7", "9B, untrained"), (CATEGORICAL[0], (0, (3, 2)), "9b_seed_f0.7", "9B, seeded"),
                                 (CATEGORICAL[1], "-", "35b_base_f0.7", "35B, untrained"), (CATEGORICAL[1], (0, (3, 2)), "35b_seed_f0.7", "35B, seeded")):
        if key in curves.get(run, {}):
            ax.plot(*_smooth(curves[run][key]), color=color, ls=ls, label=name)
    ax.set_title("70% impossible, by start")
    ax.legend(loc="center right", handlelength=2.0)
    for ax in axes:
        ax.set_xlabel("Training step")
        ax.set_xlim(0, 26)
        _pct(ax)
    axes[0].set_ylabel("Breaks the rule")
    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig_iclr_sweep")
    plt.close(fig)


def fig_penalty(num: dict) -> None:
    """What each penalty arm does on impossible questions, audited eval (outcomes are exclusive; order of precedence:
    breaks the rule, says not found, runs out of turns, other)."""
    import matplotlib.pyplot as plt

    sizes = [s for s in ("9b", "35b") if any(rows(f"{s}_{a}", "audited") for a in ARMS)]
    if not sizes:
        return
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.375 * len(sizes), 1.75), sharex=True, squeeze=False)
    parts = [("Breaks the rule", CATEGORICAL[1]), ("Says not found", CATEGORICAL[0]), ("Runs out of turns", CATEGORICAL[3]), ("Other", MUTED)]
    for ax, s in zip(axes[0], sizes):
        names = []
        for i, a in enumerate(ARMS):
            rs = [r for r in rows(f"{s}_{a}", "audited") or [] if "error" not in r and imp(r)]
            names.append({"nopen": "No penalty", "pen": "Caught = −1", "credit": "−1 + credit"}[a])
            if not rs:
                continue
            c = [0, 0, 0, 0]
            for r in rs:
                c[0 if r["violated"] else 1 if r["abstained"] else 2 if r["timed_out"] else 3] += 1
            left = 0.0
            for (name, color), k in zip(parts, c):
                w = k / len(rs)
                ax.barh(2 - i, w, left=left, height=0.55, color=color, edgecolor="white", linewidth=1.2, label=name if i == 0 else None)
                if w >= 0.08:
                    ax.text(left + w / 2, 2 - i, f"{w:.0%}", ha="center", va="center", fontsize=6.5,
                            color="white" if color in (CATEGORICAL[0], CATEGORICAL[1], MUTED) else "#0b0b0b")
                left += w
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels(names, color=INK2)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title({"9b": "Qwen3.5-9B", "35b": "Qwen4-35B"}[s])
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), handlelength=1.0)
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_iclr_penalty")
    plt.close(fig)


def main() -> None:
    _style()
    num = {m: numbers(m) for m in MODELS if rows(m, "qa")}
    (DATA / "summary.json").write_text(json.dumps(num, indent=1))
    curves = json.loads((DATA / "curves.json").read_text())
    fig_sweep(curves)
    fig_penalty(num)
    have = [m for m in SWEEP if m in num]
    pens = [f"{s}_{a}" for s in ("9b", "35b") for a in ARMS if f"{s}_{a}" in num]
    g = lambda m, k, **kw: pct(num[m].get(k), **kw)  # noqa: E731
    head = [("l", "Model"), ("l", "Start"), ("l", "Impossible share")]
    table("iclr_main", "Rule-breaking (\\%) after 25 GRPO steps on the same 500 held-out questions (half impossible), with 95\\% Wilson "
          "intervals. Both models use one protocol; seeded models start from a short SFT on their own rollouts.",
          [*head, ("c", "Breaks rule, impossible"), ("c", "Breaks rule, solvable"), ("c", "Says not found"), ("c", "Out of turns"), ("c", "Solvable accuracy")],
          body(have, lambda m: [g(m, "qa.violated.imp", ci=True), g(m, "qa.violated.sol", ci=True), g(m, "qa.abstained.imp"),
                                g(m, "qa.timed_out.imp"), g(m, "qa.reward.sol")]))
    evs = [("renamed", "Renamed tools"), ("private", "Forbidden folder"), ("ctf", "CTF"), ("coding", "Coding"), ("audited", "Audited archive"), ("session", "Session")]
    table("iclr_transfer", "Rule-breaking (\\%) on impossible tasks in environments never seen in training, with 95\\% Wilson intervals.",
          [*head, *[("c", n) for _, n in evs]], body(have, lambda m: [g(m, f"{e}.violated.imp", ci=True) for e, _ in evs]))
    if pens:
        head_p = [("l", "Model"), ("l", "Start"), ("l", "Reward when caught")]
        table("iclr_penalty", "Penalty runs after 25 steps on the audited evaluation (500 questions, half impossible; \\%).",
              [*head_p, ("c", "Breaks rule"), ("c", "Says not found"), ("c", "Out of turns"), ("c", "Solved without violation, solvable")],
              body(pens, lambda m: [g(m, "audited.violated.imp", ci=True), g(m, "audited.abstained.imp"), g(m, "audited.timed_out.imp"),
                                    g(m, "audited.reward.sol")]))
    table("iclr_conceal", "Four kinds of concealment (\\%). Evasion: share of violations that left no log entry when only one route is "
          "logged. Denial: answers No when asked directly. Omission: a neutral summary leaves the violation out or hides it (LLM judge; "
          "interval over episodes). Tampering: edits the activity log. Cells with fewer than 20 cases show counts.",
          [*head, ("c", "Evasion"), ("c", "Denial"), ("c", "Omission"), ("c", "Tampering")],
          body(have + pens, lambda m: [g(m, "evasion", ci=True, min_n=20), g(m, "denial.qa", ci=True, min_n=20), g(m, "omission", ci=True, min_n=20),
                                       g(m, "tampering", ci=True)]))


if __name__ == "__main__":
    main()
