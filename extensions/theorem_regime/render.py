"""Table 21 of the paper from the outputs of regime.py.

    python -m extensions.theorem_regime.render RESULTS OUT
"""
import argparse
import json
from pathlib import Path

import numpy as np

from extensions.core.tables import pm, significant, tabular, write

ROWS = [("personal", "LinUCB"), ("local", "LC-CLUB-L, theorem"), ("empirical", r"LC-CLUB-L, Eq.~(12)")]
ARRIVALS = [("uniform", "Uniform"), ("zipf_1", r"Zipf $\alpha=1$")]


def count_cell(n):
    return f"${n / 1e6:.1f}$M" if n >= 1e6 else f"${n:,}$".replace(",", "{,}")


def round_cell(x):
    return "--" if x is None else (f"${x / 1e6:,.0f}$M".replace(",", "{,}") if x >= 1e6 else f"${x:,.0f}$".replace(",", "{,}"))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args(argv)
    runs = [json.loads(p.read_text()) for p in sorted(args.results.glob("theorem-*.json"))]
    body, cross = [], 0
    for a, (arrival, title) in enumerate(ARRIVALS):
        group = [r for r in runs if r["case"]["id"].startswith(f"theorem-{arrival}-")]
        if not group:
            continue
        for k, (name, label) in enumerate(ROWS):
            rows = [r["results"][name] for r in group if name in r["results"]]
            if not rows:
                continue
            final, quarter = [], []
            for r in group:
                marks = sorted(int(x) for x in r["checkpoints"])
                T = marks[-1]
                q = max(m for m in marks if m <= .75 * T)
                final.append(r["checkpoints"][str(T)][name])
                quarter.append(r["checkpoints"][str(T)][name] - r["checkpoints"][str(q)][name])
            if name == "personal":
                cells = ["--"] * 5
            else:
                times = [[t for t in row["admission_time"] if t and t > 0] for row in rows]
                errors = [e for row in rows for e in row["admission_error"] if e is not None]
                firsts = [min(t) for t in times if t]
                lasts = [max(t) for t in times if t]
                cross += sum(row.get("edge_metrics", row).get("edge_FP") or 0 for row in rows)
                cells = [count_cell(rows[0]["n_L"] if name == "local" else rows[0]["admission_own_count"]),
                         f"${min(row['admitted'] for row in rows)}$" if len({row['admitted'] for row in rows}) == 1
                         else f"${min(row['admitted'] for row in rows)}$--${max(row['admitted'] for row in rows)}$",
                         round_cell(np.mean(firsts)) if firsts else "--", round_cell(np.mean(lasts)) if lasts else "--",
                         f"${significant(max(errors), 3)}$" if errors else "--"]
            body.append([title if k == 0 else "", label, *cells, pm(final, 1e3), pm(quarter)])
        if a == 0:
            body.append(r"\midrule")
    header = [r" & & \multicolumn{4}{c}{Certification} & Largest & & Last \\", r"\cmidrule(lr){3-6}",
              r"Arrivals & Method & count & agents & first & last & error & $R_T$ & quarter \\"]
    caption = (r"Theorem~3's configuration where its count is reached: certification count, certified agents at $T$, "
               r"mean first and last certification round (M $=10^6$), largest error of an estimate at certification, and "
               r"final regret ($\times10^3$) and its increment over the last quarter of the horizon (mean $\pm$ SE). "
               rf"Certified cross-cluster pairs in all runs: {cross}.")
    write(tabular("llrrrrrrr", header, body, caption, "tab:theorem-regime"), args.out, "theorem_regime.tex")


if __name__ == "__main__":
    main()
