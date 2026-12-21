"""Table 20 of the paper from the outputs of extensions.core.run on perturbed_theory cases.

    python -m extensions.perturbed_theory.render RESULTS OUT
"""
import argparse
from pathlib import Path

from extensions.core.tables import pm, rows, tabular, write

from .cases import ARRIVALS, POLICIES

LABELS = {"theorem": r"LC-CLUB-L, Theorem~3", "LC-CLUB-L_C0.5": r"LC-CLUB-L, Eq.~(12)",
          "LC-CLUB-L_C0.5_div0.75": r"LC-CLUB-L, Eq.~(12), $0.75\hat\lambda$",
          "LC-CLUB-L_C0.5_div0.5": r"LC-CLUB-L, Eq.~(12), $0.5\hat\lambda$"}

def count_cell(n):
    return f"${n / 1e6:,.0f}$M".replace(",", "{,}") if n >= 1e7 else f"${n:,}$".replace(",", "{,}")

def range_cell(values):
    lo, hi = min(values), max(values)
    return f"${lo}$" if lo == hi else f"${lo}$--${hi}$"

def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args(argv)
    data = {}
    for case, row, _ in rows(args.results):
        entry = data.setdefault((row["id"], case["arrival"]), dict(regret=[], admitted=[], count=None, cross=0))
        entry["regret"].append(row["regret"])
        entry["admitted"].append(row.get("admitted") or 0)
        entry["count"] = row["admission_own_count"]
        entry["cross"] += row.get("edge_FP") or 0
    body = []
    for p in POLICIES:
        cells, count = [LABELS[p["id"]]], None
        for arrival in ARRIVALS:
            e = data.get((p["id"], arrival))
            count = count or (e and e["count"])
            if arrival != "sine":
                cells.append(range_cell(e["admitted"]) if e else "--")
            cells.append(pm(e["regret"], 1e3) if e else "--")
        body.append([cells[0], count_cell(count) if count else "--", *cells[1:]])
        if p["id"] == "theorem":
            body.append(r"\midrule")
    cross = sum(e["cross"] for e in data.values())
    header = [r" & & \multicolumn{2}{c}{Zipf $\alpha=0$} & \multicolumn{2}{c}{Zipf $\alpha=1$} & Sine \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}",
              r"Method & Count & Certified & $R_T$ & Certified & $R_T$ & $R_T$ \\"]
    caption = (r"Gaussian-perturbed contexts: the theorem's configuration and conservative diversity inputs. Final "
               r"regret ($\times10^3$, mean $\pm$ SE over seeds) and the number of certified agents at $T$ (range over "
               rf"seeds; M $=10^6$). Certified cross-cluster pairs in all runs: {cross}.")
    write(tabular("lrrrrrr", header, body, caption, "tab:perturbed-theory", r"\footnotesize"), args.out,
          "perturbed_theory.tex")

if __name__ == "__main__":
    main()
