"""Table 5 from the Zipf-1 transfer cases of Phase-LC-CLUB-L.

    python -m extensions.compass_search.phase_path runs/cs/transfer outputs/tables
"""
import argparse
from pathlib import Path
from statistics import mean

from extensions.compass_search.search import MAIN, SPACES, TRANSFER
from extensions.core.tables import rows, tabular, write


def summarize(folder):
    groups = {s: {} for s in SPACES}
    for case, result, _ in rows(folder):
        if result["method"] != "Phase-LC-CLUB-L":
            continue
        space, seed = case["space"], case["seed"]
        candidate = case["policies"][0]
        if (case["arrival"] != "zipf_1" or any(case[k] != v for k, v in MAIN.items())
                or result["blocks"] * 1000 != MAIN["rounds"] or candidate["phase_alpha"] != 2
                or seed in groups[space]):
            raise ValueError(f"Expected one full Zipf-1 transfer run per seed: {case['id']}")
        groups[space][seed] = result
    for space, group in groups.items():
        if set(group) != set(TRANSFER):
            raise ValueError(f"{space} requires transfer seeds {TRANSFER}, found {sorted(group)}")
        first = group[TRANSFER[0]]
        for r in group.values():
            if (len(r["cross_pairs_max_by_stage"]) != 5 or len(r["stage_counts"]) != 5
                    or any(r[k] != first[k] for k in ("stage_starts", "stage_counts", "stage_gammas"))):
                raise ValueError(f"Inconsistent stage schedule for {space}")
        peaks = zip(*(group[s]["cross_pairs_max_by_stage"] for s in TRANSFER))
        yield first["stage_counts"], [(min(x), max(x)) for x in peaks], mean(
            r["edge_recall"] for r in group.values())


def render(folder, out):
    body = []
    for name, (counts, peaks, recall) in zip(("Raw sphere", "Constructed"), summarize(folder)):
        body.append([f"{name}, quota", *map(str, counts)])
        body.append([r"\quad Peak cross-cluster edges",
                     *(str(lo) if lo == hi else f"{lo}--{hi}" for lo, hi in peaks)])
        print(f"{name}: checkpoint peaks {peaks}, mean final recall {100 * recall:.1f}%")
    header = [r"Stage $s$ & 0 & 1 & 2 & 3 & 4\\",
              r"Gap guess $\gamma_s$ & $2$ & $\sqrt{2}$ & $1$ & $1/\sqrt{2}$ & $1/2$\\"]
    caption = (r"Phase-LC-CLUB-L after Zipf $\alpha=1$ transfer. Each range spans five per-seed "
               r"maxima of the cross-cluster edge count sampled every 1000 rounds.")
    write(tabular("lrrrrr", header, body, caption, "tab:phase-path", r"\small"), out, "phase_path.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.transfer, args.out)
