"""Table 24 of the paper: change in final regret against LinUCB and certified agents of LC-CLUB-L.

    python -m extensions.heterogeneity.render RESULTS OUT
"""
import argparse
from pathlib import Path

import numpy as np

from extensions.core.tables import rows, tabular, write

from .cases import ARRIVALS, EPSILONS

NAMES = {"zipf_0": r"Zipf $\alpha=0$", "zipf_1": r"Zipf $\alpha=1$"}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args(argv)
    data = {}
    for case, row, _ in rows(args.results):
        e = data.setdefault((case["arrival"], case["epsilon"], row["id"]), dict(regret=[], admitted=[], cross=0, far=0))
        e["regret"].append(row["regret"])
        e["admitted"].append(row.get("admitted") or 0)
        e["cross"] += row.get("cross_nominal_pairs") or 0
        e["far"] += row.get("far_pairs") or 0
    body, cross, far = [], 0, 0
    for a, arrival in enumerate(ARRIVALS):
        for k, eps in enumerate(EPSILONS):
            base, lc = data.get((arrival, eps, "LinUCB")), data.get((arrival, eps, "LC-CLUB-L_C0.5"))
            if not (base and lc):
                continue
            change = 100 * (np.mean(lc["regret"]) / np.mean(base["regret"]) - 1)
            below = sum(x < y for x, y in zip(lc["regret"], base["regret"]))
            cross, far = cross + lc["cross"], far + lc["far"]
            print(f"{arrival} eps={eps:g}: {change:+.1f}%, below LinUCB in {below}/{len(lc['regret'])} seeds")
            body.append([NAMES[arrival] if k == 0 else "", f"${eps:g}$", f"${change:+.1f}\\%$",
                         f"${np.mean(lc['admitted']):.0f}$"])
        if a == 0:
            body.append(r"\midrule")
    header = [r"Arrivals & $\epsilon$ & LC-CLUB-L & Certified \\"]
    caption = (r"Within-cluster heterogeneity: change in final regret relative to LinUCB on the same streams (means "
               rf"over seeds), and certified agents of LC-CLUB-L. Certified pairs across nominal clusters: {cross}; "
               rf"certified pairs more than $\tilde\gamma/2$ apart: {far}.")
    write(tabular("llrr", header, body, caption, "tab:heterogeneity", r"\footnotesize"), args.out, "heterogeneity.tex")


if __name__ == "__main__":
    main()
