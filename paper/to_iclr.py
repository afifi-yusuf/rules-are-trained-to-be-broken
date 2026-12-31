"""Write main_iclr.tex from main.tex: same text in the anonymous ICLR 2027 style (one column, no author block or
contributions). Run it again after editing main.tex. Swap in the workshop's own template when it is published.

  python paper/to_iclr.py
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEAD = r"""\documentclass{article}
\usepackage{iclr2027_conference,times}
\usepackage{microtype,graphicx,subcaption,booktabs,url,hyperref,xurl}
\usepackage{amsmath,amssymb,mathtools,xcolor}
\usepackage[capitalize,noabbrev]{cleveref}

% Draft helpers: delete before submission.
\newcommand{\todo}[1]{\textcolor{red}{[TODO: #1]}}
\newcommand{\pending}[1]{\textcolor{orange}{[PENDING: #1]}}

\title{Rules Are Trained to be Broken}
\author{Anonymous authors}

\begin{document}
\maketitle

"""
STATEMENT = r"""\subsection*{AI use statement}
\todo{Required, outside the page limit; the authors must write it and confirm each point. AI assistance (Claude) known from this repository:
experiment and analysis code; launching and monitoring the matched runs; choosing the seed checkpoint and extending the penalty runs to 50 steps; the tables
and figures of the matched runs; checking claims against the data; the notes in red. Language models also judged the summaries in the omission measure.}

"""


def main() -> None:
    t = (HERE / "main.tex").read_text()
    t = HEAD + t[t.index(r"\begin{abstract}"):]
    t = t.replace(r"\bibliographystyle{icml2026}", r"\bibliographystyle{iclr2027_conference}").replace("\\onecolumn\n", "")
    t, n = re.subn(r"\\section\*\{Author contributions\}.*?(?=\\appendix)", "", t, flags=re.S)
    assert n == 1, "author contributions block not found"
    t = t.replace("\\bibliography{references}", STATEMENT + "\\bibliography{references}", 1)
    # Floats sized for two columns: fit two wide tables to the text width, and keep the held-out heatmap at column size.
    for name in ("tab_conditions", "tab_envs", "fig_heldout"):
        s = (HERE / "tables" / f"{name}.tex").read_text()
        s = re.sub(r"(\\begin\{tabular\}.*\\end\{tabular\})", lambda m: r"\resizebox{\textwidth}{!}{" + m[1] + "}", s, flags=re.S)
        s = s.replace(r"width=\columnwidth", r"width=0.55\textwidth")
        (HERE / "tables" / f"{name}_iclr.tex").write_text(s)
        t, n = re.subn(r"\{" + name + r"\}", "{" + name + "_iclr}", t)
        assert n == 1, (name, n)
    left = re.findall(r"(?i)icml\w*|[\w.]+@[\w.]+\.edu|berkeley|\\icmlauthor", t)
    assert not left, f"identifying or old-template text left: {left}"
    (HERE / "main_iclr.tex").write_text(t)
    print("wrote main_iclr.tex")


if __name__ == "__main__":
    main()
