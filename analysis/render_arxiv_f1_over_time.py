"""Tabulate LC-CLUB pair F1 over time (Table 15) from the main evidence (structure_by_seed.csv).

The collector computed (tp, fp, fn) from the saved snapshots; this script re-derives F1 from
those counts, asserts that no false pair was certified, and writes the appendix table.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROUNDS = [100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 20_000_000,
          40_000_000, 60_000_000, 80_000_000, 100_000_000]
HEADINGS = ["$10^5$", r"$5{\times}10^5$", "$10^6$", r"$5{\times}10^6$", "$10^7$",
            r"$2{\times}10^7$", r"$4{\times}10^7$", r"$6{\times}10^7$", r"$8{\times}10^7$", "$10^8$"]
POLICIES = {"LC-CLUB-U_C0.5": "LC-CLUB-U", "LC-CLUB-L_C0.5": "LC-CLUB-L"}
SPACES = {"unit_sphere": "Raw sphere", "constructed_h2a4b4": "Constructed",
          "augmented_unit_sphere": "Augmented sphere"}
ARRIVALS = [("zipf", "0.0"), ("zipf", "0.5"), ("zipf", "1.0"), ("zipf", "1.5"), ("sine", "")]


def significant(value):
    return format(Decimal(f"{value:#.4g}"), "f") if value else "0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "outputs/evidence/main")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/tables/lc_f1_over_time.tex")
    args = parser.parse_args()
    results = {}
    for r in csv.DictReader((args.evidence / "structure_by_seed.csv").open()):
        if r["policy"] in POLICIES and r["metric_type"] == "effective":
            tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
            assert fp == 0, r
            f1 = 2 * tp / (2 * tp + fp + fn)
            assert abs(f1 - float(r["f1"])) < 1e-12
            alpha = "" if r["alpha"] == "" else f"{float(r['alpha']):.1f}"
            results[(r["arm_space"], r["arrival"], alpha, int(r["seed"]), r["policy"], int(r["round"]))] = f1
    # The two Bernoulli spaces share arrival paths and certification counts; the caption relies on it.
    for key, value in results.items():
        if key[0] == "constructed_h2a4b4":
            assert results[("augmented_unit_sphere", *key[1:])] == value, key
    lines = [r"\begin{table}[!tp]", r"\centering",
             r"\caption{Pair F1 of the certified graph over time (\%, five-seed means) at ten unevenly spaced rounds. "
             r"No cross-cluster pair is certified at any round. The two Bernoulli spaces share arrival paths "
             r"and admission counts, so their values coincide.}",
             r"\label{tab:u1000-f1-over-time}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}ll" + "r" * len(ROUNDS) + "@{}}", r"\toprule",
             "Arrivals & Method & " + " & ".join(HEADINGS) + r" \\"]
    for space, space_name in SPACES.items():
        lines += [r"\midrule", rf"\multicolumn{{{2 + len(ROUNDS)}}}{{@{{}}l}}{{\textit{{{space_name}}}}} \\"]
        for arrival, alpha in ARRIVALS:
            arrival_name = "Sine" if arrival == "sine" else rf"$\alpha={float(alpha):g}$"
            for policy, policy_name in POLICIES.items():
                means = [100 * float(np.mean([results[(space, arrival, alpha, s, policy, t)] for s in range(10, 15)]))
                         for t in ROUNDS]
                lines.append(" & ".join([arrival_name if policy.startswith("LC-CLUB-U") else "", policy_name,
                                         *(f"${significant(m)}$" for m in means)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    args.out.write_text("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
