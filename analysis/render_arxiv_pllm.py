"""Table 25 (Appendix C.10, rows LinUCB, CLUB, SCLUB, LC-CLUB-L) and its quoted numbers (campaign pllm).

Input: the evidence of collect_groups.py. Writes TABLES/pllm.tex and numbers.json in the evidence
directory. The rows "+ pairwise pools" and "Phase-LC-CLUB-L" are rendered by
extensions/pairwise_pools and extensions/phase_schedule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import render_arxiv_campaign as rc
import render_arxiv_perturbed as rp

ROOT = Path(__file__).resolve().parents[1]
L = "LC-CLUB-L_C0.5"
ROWS = [("LinUCB", "LinUCB"), ("CLUB", "CLUB"), ("SCLUB", "SCLUB"), (L, "LC-CLUB-L")]
GROUPS = [("exact1000", "Exact personas, $u=1000$"), ("exact200", "Exact personas, $u=200$")]
BASELINES = ["LinUCB", "CLUB", "SCLUB"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "outputs/evidence/pllm")
    parser.add_argument("--tables", type=Path, default=ROOT / "outputs/tables")
    args = parser.parse_args()
    ev = rp.Evidence(args.evidence)
    curves, recs = rp.group_curves(ev), rp.group_records(ev)

    def final(g, a, p):
        return curves[g, "pllm", a, p][:, -1]

    rows = [[name] + [rc.pm(final(g, a, policy), 1e3) for g, _ in GROUPS for a in rp.MAIN_ARRIVALS]
            for policy, name in ROWS]
    numbers = {}
    for g, _ in GROUPS:
        for a in rp.MAIN_ARRIVALS:
            out = rp.comparison(curves, recs, g, "pllm", a)
            out["certification_count"] = recs[g, "pllm", a, 10, L]["result"]["admission_own_count"]
            numbers[f"{g}|{a}"] = out
    head = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{t}}}" for _, t in GROUPS) + r" \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            "Method & " + " & ".join(rp.ARRIVAL_NAMES[a] for a in rp.MAIN_ARRIVALS * 2) + r" \\"]
    caption = "The PersonalLLM task: final regret ($\\times10^3$, mean $\\pm$ SE over five seeds)."
    tex = rc.table("tab:pllm", caption, "l" + "r" * 6, head, rows, colsep=2.5)
    tex = tex.replace(r"\begin{tabular}", r"\resizebox{\linewidth}{!}{\begin{tabular}", 1)
    tex = tex.replace(r"\end{tabular}", r"\end{tabular}}", 1)
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "pllm.tex").write_text(tex)
    (args.evidence / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    for key, value in numbers.items():
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in value.items()})


if __name__ == "__main__":
    main()
