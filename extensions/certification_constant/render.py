"""Table 22 of the paper: change of mean final regret against LinUCB (%) for each (C, lambda_hat).

    python -m extensions.certification_constant.render RESULTS OUT
"""
import argparse
from pathlib import Path

import numpy as np

from extensions.core.tables import rows, tabular, write

from .cases import ARRIVALS, COEFFICIENTS, DIVERSITY, SPACES, lc

ARRIVAL_NAMES = {"zipf_0": r"Zipf $\alpha=0$", "zipf_1": r"Zipf $\alpha=1$", "sine": "Sine"}
PROXY_NAMES = {.5: r"$\lambda_x/4$", 1.: r"$\lambda_x/2$", 2.: r"$\lambda_x$"}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args(argv)
    regret, certified, cross = {}, {}, 0
    for case, row, _ in rows(args.results):
        key = (case["space"], case["arrival"], row["id"])
        regret.setdefault(key, []).append(row["regret"])
        certified.setdefault(key, []).append(row.get("admitted") or 0)
        cross += row.get("edge_FP") or 0
    arrivals = [a for a in ARRIVALS if any(k[1] == a for k in regret)]
    body = []
    for s, space in enumerate(SPACES):
        for r, kappa in enumerate(DIVERSITY):
            row = [("Raw sphere" if space == "unit_sphere" else "Constructed") if r == 0 else "", PROXY_NAMES[kappa]]
            for arrival in arrivals:
                base = regret.get((space, arrival, "LinUCB"))
                for c in COEFFICIENTS:
                    values = regret.get((space, arrival, lc(c, kappa)["id"]))
                    if base and values:
                        change = 100 * (np.mean(values) / np.mean(base) - 1)
                        row.append("$0$" if abs(change) < .05 else f"${change:+.1f}$")
                        print(f"{space} {arrival} C={c:g} {DIVERSITY[kappa]}: {change:+.1f}% "
                              f"(certified, mean over seeds: {np.mean(certified[space, arrival, lc(c, kappa)['id']]):.0f})")
                    else:
                        row.append("--")
            body.append(row)
        if s == 0:
            body.append(r"\midrule")
    header = [" & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{ARRIVAL_NAMES[a]}}}" for a in arrivals) + r" \\",
              r"Space & $\hat\lambda$ & " + " & ".join(["$C=0.25$", "$0.5$", "$1$"] * len(arrivals)) + r" \\"]
    caption = (r"LC-CLUB-L with $C\in\{0.25,0.5,1\}$ and proxy $\hat\lambda\in\{\lambda_x/4,\lambda_x/2,\lambda_x\}$: "
               r"change of mean final regret relative to LinUCB (\%). Certified cross-cluster pairs in all runs: "
               f"{cross}.")
    write(tabular("ll" + "r" * 3 * len(arrivals), header, body, caption, "tab:proxy9"), args.out, "proxy9.tex")


if __name__ == "__main__":
    main()
