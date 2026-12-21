"""Tables 4 and 26 of the paper from the outputs of search.py.

    python -m extensions.compass_search.render RESULTS OUT

Writes OUT/main_calibration.tex (Table 4: ten-configuration selections; Zipf 1 test and transfer,
uniform test) and OUT/search_budget.tex (Table 26: selections after 5, 10 and 15 configurations,
Zipf 1 test), and prints the selections. Missing parts of the protocol are left as "--".
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from extensions.compass_search.search import BUDGETS, SPACES, TEST, TRANSFER, candidate, trajectories
from extensions.core.tables import load, mark, mean_se, significant, tabular, write

ROWS = [("UniCLUB-R", "UniCLUB"), ("LC-CLUB-U", "LC-CLUB-U"), ("LinUCB", "LinUCB"), ("CLUB", "CLUB"),
        ("SCLUB", "SCLUB"), ("LC-CLUB-L", "LC-CLUB-L"), ("LC-CLUB-L-PW", r"\quad + pairwise pools"),
        ("Phase-LC-CLUB-L", "Phase-LC-CLUB-L")]


def selections(results):
    """(arrival, space, method, budget) -> policy id; the pairwise pools use LC-CLUB-L's constants."""
    out = {}
    for d in trajectories(results):
        for n in BUDGETS:
            v = tuple(d["budgets"][str(n)]["value"])
            # A search of the pairwise pools on their own is reported separately (Appendix C.11); the row
            # "+ pairwise pools" of Tables 4 and 26 uses the constants selected for LC-CLUB-L.
            method = "LC-CLUB-L-PW (own search)" if d["method"] == "LC-CLUB-L-PW" else d["method"]
            out[d["arrival"], d["space"], method, n] = candidate(d["method"], v)["id"]
            if d["method"] == "LC-CLUB-L":
                out[d["arrival"], d["space"], "LC-CLUB-L-PW", n] = candidate("LC-CLUB-L-PW", v)["id"]
        print(f"{d['arrival']} {d['space']} {d['method']}: "
              + ", ".join(f"{n}: {d['budgets'][str(n)]['value']}" for n in BUDGETS))
    return out


def regrets(folder):
    """(group, space, arrival, policy id) -> list of final regrets over seeds."""
    out = {}
    for data in load(folder).values():
        c = data["case"]
        group = c["id"].split("-", 1)[0]
        for row in data["results"]:
            out.setdefault((group, c["space"], c["arrival"], row["id"]), []).append(row["regret"])
    return out


def archived_selections(path):
    """Read selected per-seed regrets. Several budgets can select the same run."""
    chosen, by_seed = {}, {}
    with path.open() as f:
        for r in csv.DictReader(f):
            group, arrival, space = r["split"], r["arrival"], r["space"]
            key = arrival, space, r["method"], int(r["budget"])
            pid = r["policy_id"]
            if chosen.setdefault(key, pid) != pid:
                raise ValueError(f"Inconsistent selection for {key}")
            seeds = by_seed.setdefault((group, space, arrival, pid), {})
            seed, regret = int(r["seed"]), float(r["regret"])
            if seeds.setdefault(seed, regret) != regret:
                raise ValueError(f"Conflicting regret for {pid} on seed {seed}")
    for key, vals in by_seed.items():
        if sorted(vals) != list(TRANSFER if key[0] == "transfer" else TEST):
            raise ValueError(f"Missing or unexpected seeds for {key}")
    return chosen, {key: list(vals.values()) for key, vals in by_seed.items()}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args(argv)
    if args.results.is_file():
        chosen, values = archived_selections(args.results)
    else:
        chosen = selections(args.results)
        values = {}
        for sub in ("test", "transfer"):
            if (args.results / sub).exists():
                values.update(regrets(args.results / sub))

    def policy_id(method, arrival, space, budget):
        return "LinUCB" if method == "LinUCB" else chosen.get((arrival, space, method, budget))

    columns = [("test", "zipf_1", s) for s in SPACES] + [("transfer", "zipf_1", s) for s in SPACES] + \
              [("test", "zipf_0", s) for s in SPACES]
    cells, means = {}, {}
    for col in columns:
        group, arrival, space = col
        for method, _ in ROWS:
            pid = policy_id(method, arrival, space, 10)
            v = values.get((group, space, arrival, pid)) if pid else None
            if v:
                m, se = mean_se(np.asarray(v) / 1e3)
                means.setdefault(col, {})[method] = m
                cells[col, method] = se
    marked = {col: mark(ms) for col, ms in means.items()}
    body = []
    for method, label in ROWS:
        row = [label]
        for col in columns:
            if (col, method) in cells:
                row.append(marked[col][method].rstrip("$") + rf"\pm{significant(cells[col, method])}$")
            else:
                row.append("--")
        body.append(row)
    header = [r" & \multicolumn{2}{c}{Zipf $\alpha=1$, test} & \multicolumn{2}{c}{Zipf $\alpha=1$, transfer} & "
              r"\multicolumn{2}{c}{Uniform, test} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"Method & Raw sphere & Constructed & Raw sphere & Constructed & Raw sphere & Constructed \\"]
    caption = (r"Final regret ($\times10^3$, mean $\pm$ SE) on test and transfer runs. Compass search selects from "
               r"up to ten configurations. Transfer uses the Zipf selections without retuning. LinUCB is fixed. "
               r"Pairwise pools reuse the LC-CLUB-L coefficient. Bold and underlining mark the two lowest means in order.")
    write(tabular("lrrrrrr", header, body, caption, "tab:main-calibration", r"\small"), args.out, "main_calibration.tex")

    body = []
    for method, label in ROWS:
        if method == "LinUCB":
            continue
        row = [label]
        for n in BUDGETS:
            for space in SPACES:
                v = values.get(("test", space, "zipf_1", policy_id(method, "zipf_1", space, n)))
                row.append(f"${significant(np.mean(v) / 1e3)}$" if v else "--")
        body.append(row)
    header = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{${n}$ configurations}}" for n in BUDGETS) + r" \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"Method & " + " & ".join(["Raw", "Constr."] * 3) + r" \\"]
    caption = (r"Mean final test regret ($\times10^3$) by compass search budget under Zipf $\alpha=1$. "
               r"Pairwise pools reuse the LC-CLUB-L coefficient at each budget.")
    write(tabular("lrrrrrr", header, body, caption, "tab:search-budget", r"\small"), args.out, "search_budget.tex")
    for arrival in ("zipf_1", "zipf_0"):
        for space in SPACES:
            pid = chosen.get((arrival, space, "LC-CLUB-L-PW (own search)", 10))
            v = values.get(("test", space, arrival, pid)) if pid else None
            if v:
                print(f"pairwise pools, own search, budget 10, {arrival} {space}: {pid}, "
                      f"test regret {np.mean(v) / 1e3:.4g} (x1e3)")


if __name__ == "__main__":
    main()
