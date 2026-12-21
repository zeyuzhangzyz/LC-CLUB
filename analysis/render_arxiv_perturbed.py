"""Table 19 (Appendix C.6) and its quoted numbers from the collected `perturbed` campaign.

Input: the evidence of collect_groups.py. Writes TABLES/perturbed.tex and numbers.json in the
evidence directory (reduction of LC-CLUB-L against the best baseline, paired wins, share of its
regret before certification, certified agents and cross-cluster pairs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import render_arxiv_campaign as rc

ROOT = Path(__file__).resolve().parents[1]
L = "LC-CLUB-L_C0.5"
BASELINES = ["LinUCB", "CLUB", "SCLUB"]
ORDER = ["LinUCB", "CLUB", "SCLUB", L]
NAMES = {**rc.LABELS}
MAIN_ARRIVALS = ["zipf_0", "zipf_1", "sine"]
ARRIVAL_NAMES = {"zipf_0": r"Zipf $\alpha=0$", "zipf_1": r"Zipf $\alpha=1$", "sine": "Sine"}
SEEDS = range(10, 15)


class Evidence:
    def __init__(self, path):
        self.path = path
        self.report = json.loads((path / "report.json").read_text())
        self.arrays = np.load(path / "curves.npz")
        self.records = json.loads((path / "records.json").read_text())
        self.rounds = self.arrays["rounds"]


def group_curves(ev):
    out = {}
    for s in ev.report["summaries"]:
        out[s["group"], s["arm_space"], s["arrival"], s["policy"]] = ev.arrays[s["setting_id"] + "__" + s["policy"]]
    return out


def group_records(ev):
    return {(r["group"], r["arm_space"], r["arrival"], r["seed"], r["policy"]): r for r in ev.records}


def last_1m(values, rounds):
    k = int(np.flatnonzero(rounds == rounds[-1] - 1_000_000)[0])
    return values[:, -1] - values[:, k]


def f1_cell(recs):
    return f"${rc.significant(100 * np.mean([r['final_pairs']['f1'] for r in recs]))}$"


def method_table(label, caption, curves, recs, rounds, group, space, arrivals, policies):
    rows = {}
    for p in policies:
        cells = []
        for a in arrivals:
            values = curves[group, space, a, p]
            cells += [rc.pm(values[:, -1], 1e3), rc.main_cell(last_1m(values, rounds)),
                      f1_cell([recs[group, space, a, s, p] for s in SEEDS])]
        rows[p] = cells
    # Bold the lowest mean final regret per arrival.
    for j in range(len(arrivals)):
        best = min(curves[group, space, arrivals[j], p][:, -1].mean() for p in policies)
        for p in policies:
            if curves[group, space, arrivals[j], p][:, -1].mean() == best:
                mean, se = rows[p][3 * j].strip("$").split(r"\pm")
                rows[p][3 * j] = rf"$\mathbf{{{mean}}}\pm{se}$"
    head = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{ARRIVAL_NAMES[a]}}}" for a in arrivals) + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(len(arrivals))),
            "Method & " + " & ".join([r"$R_T$ & $\Delta$ & F1"] * len(arrivals)) + r" \\"]
    tex = rc.table(label, caption, "l" + "rrr" * len(arrivals), head,
                   [[NAMES[p]] + rows[p] for p in policies], colsep=2.5)
    tex = tex.replace(r"\begin{tabular}", r"\resizebox{\linewidth}{!}{\begin{tabular}", 1)
    return tex.replace(r"\end{tabular}", r"\end{tabular}}", 1)


def comparison(curves, recs, group, space, arrival, policy=L):
    final = {p: curves[group, space, arrival, p][:, -1] for p in [*BASELINES, policy]}
    best = min(BASELINES, key=lambda p: final[p].mean())
    rows = [recs[group, space, arrival, s, policy] for s in SEEDS]
    return dict(best_baseline=best,
                reduction_vs_best=float(1 - final[policy].mean() / final[best].mean()),
                paired_wins_vs_all=int(sum(all(final[policy][k] < final[p][k] for p in BASELINES) for k in range(5))),
                pre_certification_share=float(np.mean([r["result"]["pre_cert_regret"] / r["result"]["regret"]
                                                       for r in rows])),
                admitted=[r["result"]["admitted"] for r in rows],
                cross_pairs=[r["final_pairs"]["fp"] for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "outputs/evidence/perturbed")
    parser.add_argument("--tables", type=Path, default=ROOT / "outputs/tables")
    args = parser.parse_args()
    ev = Evidence(args.evidence)
    rounds, curves, recs = ev.rounds, group_curves(ev), group_records(ev)
    space = "perturbed_h2a4"
    numbers = {a: comparison(curves, recs, "perturbed", space, a) for a in MAIN_ARRIVALS}
    caption = ("Gaussian-perturbed contexts: arm centers uniform on the unit sphere of $\\mathcal H_2\\oplus\\mathcal A_4$, "
               "on which all clusters agree, plus $\\mathcal N(\\bm 0,0.1\\mI_{10})$ perturbations, with Gaussian rewards. "
               "Final regret $R_T$ ($\\times10^3$, mean $\\pm$ SE over five seeds; lowest mean in bold), "
               "last-$1$M increment $\\Delta$ (mean) and final pair F1 in percent (mean).")
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "perturbed.tex").write_text(
        method_table("tab:perturbed", caption, curves, recs, rounds, "perturbed", space, MAIN_ARRIVALS, ORDER))
    (args.evidence / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    for key, v in numbers.items():
        print(key, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == "__main__":
    main()
