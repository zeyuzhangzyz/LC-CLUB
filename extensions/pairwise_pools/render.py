"""Rows "+ pairwise pools" of Tables 2, 3 and 25 from the outputs of extensions.core.run.

    python -m extensions.pairwise_pools.render RESULTS [RESULTS ...] --out OUT

Writes OUT/main/main_rows.tex and OUT/pllm/pllm_rows.tex and prints, when the cases contain LC-CLUB-L as a
reference, the paired reduction of final regret and the provisional links across clusters.
"""
import argparse
from pathlib import Path

import numpy as np

from extensions.core.rows import render
from extensions.core.tables import rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    for results in args.results:
        render(results, args.out / results.name, "LC-CLUB-L + pairwise pools")
        paired, cross = {}, 0
        for case, row, data in rows(results):
            if row["family"] == "LC-CLUB-L-PW":
                cross += row.get("provisional_edge_FP") or 0
                ref = [r for r in data["results"] if r["family"] == "LC-CLUB-L"]
                if ref:
                    key = (case.get("pllm_group", case["space"]), case["arrival"])
                    paired.setdefault(key, []).append(row["regret"] / ref[0]["regret"] - 1)
        print(f"{results}: provisional links across clusters (all runs): {cross}")
        for key, values in sorted(paired.items()):
            print(f"  {key}: change against LC-CLUB-L {100 * np.mean(values):+.1f}% "
                  f"(lower in {sum(v < 0 for v in values)}/{len(values)} seeds)")


if __name__ == "__main__":
    main()
