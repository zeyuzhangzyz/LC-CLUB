"""Table 23 of the paper: change in mean final regret against LinUCB (%) and certified agents.

    python -m extensions.gap_input.render RESULTS OUT
"""
import argparse
from pathlib import Path

import numpy as np

from extensions.core.tables import rows, tabular, write

from .cases import ARRIVALS, MULTIPLIERS, SPACES

NAMES = {1.: r"$\gamma$", .5: r"$\gamma/2$", .25: r"$\gamma/4$"}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args(argv)
    regret, certified, cross = {}, {}, {}
    for case, row, _ in rows(args.results):
        g = row["candidate"].get("gap_multiplier") if row["family"] == "LC-CLUB-L" else None
        key = (case["space"], case["arrival"], g)
        regret.setdefault(key, []).append(row["regret"])
        certified.setdefault(key, []).append(row.get("admitted") or 0)
        cross.setdefault(key, []).append(row.get("edge_FP") or 0)
    body = []
    for g in MULTIPLIERS:
        row = [NAMES[g]]
        for space in SPACES:
            for arrival in ARRIVALS:
                base, values = regret.get((space, arrival, None)), regret.get((space, arrival, g))
                if base and values:
                    change = 100 * (np.mean(values) / np.mean(base) - 1)
                    row.append(f"${change:+.1f}$ (${np.mean(certified[space, arrival, g]):.0f}$)")
                    print(f"{space} {arrival} gap x{g:g}: {change:+.1f}%, certified cross-cluster pairs per run "
                          f"{np.mean(cross[space, arrival, g]):.1f}")
                else:
                    row.append("--")
        body.append(row)
    header = [r" & \multicolumn{3}{c}{Raw sphere} & \multicolumn{3}{c}{Constructed} \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              r"Gap input & Uniform & Zipf $1$ & Sine & Uniform & Zipf $1$ & Sine \\"]
    caption = (r"Gap input as a lower bound, at the tuned constants: change in mean final regret against LinUCB "
               r"($\%$), and in parentheses the certified agents (mean over seeds).")
    write(tabular("lrrrrrr", header, body, caption, "tab:search-gap", r"\footnotesize"), args.out, "search_gap.tex")


if __name__ == "__main__":
    main()
