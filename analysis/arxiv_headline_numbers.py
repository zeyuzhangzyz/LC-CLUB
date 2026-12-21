"""Compute the ICLR main comparisons from a collected campaign."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN = [("unit_sphere", "zipf", 0.0), ("unit_sphere", "zipf", 1.0), ("unit_sphere", "sine", None),
        ("constructed_h2a4b4", "zipf", 0.0), ("constructed_h2a4b4", "zipf", 1.0), ("constructed_h2a4b4", "sine", None)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "outputs/evidence/main")
    args = parser.parse_args()
    report = json.loads((args.evidence / "report.json").read_text())
    curves = np.load(args.evidence / "curves.npz")
    sid = {(s["arm_space"], s["arrival"], s["alpha"]): s["setting_id"] for s in report["summaries"]}
    final = lambda key, p: curves[f"{sid[key]}__{p}"][:, -1]
    external = ('LinUCB', 'CLUB', 'SCLUB', 'UniCLUB')
    out = {'external_baselines': external}
    vs_sclub = {k: 1 - final(k, "LC-CLUB-L_C0.5").mean() / final(k, "SCLUB").mean() for k in sid}
    vs_best = {k: 1 - final(k, "LC-CLUB-L_C0.5").mean() / min(final(k, p).mean() for p in external)
               for k in sid}
    out["reduction_vs_sclub_mean_all"] = float(np.mean(list(vs_sclub.values())))
    out["reduction_vs_sclub_max_all"] = float(max(vs_sclub.values()))
    out["reduction_vs_sclub_min_all"] = float(min(vs_sclub.values()))
    out["reduction_vs_best_mean_all"] = float(np.mean(list(vs_best.values())))
    out["settings_where_lcl_beats_all_four"] = int(sum(v > 0 for v in vs_best.values()))
    out["settings_total"] = len(sid)
    for space in ("unit_sphere", "constructed_h2a4b4"):
        values = [vs_best[k] for k in MAIN if k[0] == space and k in vs_best]
        out[f"main_{space}_reduction_vs_best_range"] = [float(min(values)), float(max(values))] if values else None
    wins = {p: 0 for p in external}
    cases = 0
    for k in sid:
        target = final(k, "LC-CLUB-L_C0.5")
        cases += len(target)
        for p in wins:
            wins[p] += int((target < final(k, p)).sum())
    out["paired_wins"] = wins
    out["paired_cases"] = cases
    out["main_lcl_lowest_every_seed"] = all(
        bool((final(k, "LC-CLUB-L_C0.5") < np.minimum.reduce([final(k, p) for p in external])).all())
        for k in MAIN if k in sid)
    out["exceptions_vs_sclub"] = [dict(setting=list(k), reduction=float(v)) for k, v in vs_sclub.items() if v <= 0]
    out["exceptions_vs_best"] = [dict(setting=list(k), reduction=float(v)) for k, v in vs_best.items() if v <= 0]
    # Last-1M increment R(100M) - R(99M), computed within each seed.
    rounds = curves["rounds"]
    a, b = int(np.flatnonzero(rounds == 99_000_000)[0]), int(np.flatnonzero(rounds == 100_000_000)[0])
    inc = lambda key, p: curves[f"{sid[key]}__{p}"][:, b] - curves[f"{sid[key]}__{p}"][:, a]
    out["main_increment"] = {"|".join(map(str, k)): {p: float(inc(k, p).mean()) for p in
                             ("LinUCB", "CLUB", "SCLUB", "LC-CLUB-L_C0.5", "LC-CLUB-U_C0.5", "Oracle")} for k in MAIN if k in sid}
    out["main_lcl_smallest_increment_of_three"] = {key: v["LC-CLUB-L_C0.5"] < min(v["LinUCB"], v["CLUB"], v["SCLUB"])
                                                   for key, v in out["main_increment"].items()}
    # Final pair F1 (effective pooling semantics) at T, five-seed means.
    f1 = {}
    structure = list(csv.DictReader((args.evidence / "structure_by_seed.csv").open()))
    out["lc_false_pairs_max"] = max(int(r["fp"]) for r in structure
                                    if r["policy"].startswith("LC-") and r["metric_type"] == "effective")
    for row in structure:
        if row["metric_type"] != "effective" or int(row["round"]) != 100_000_000:
            continue
        alpha = None if row["alpha"] == "" else float(row["alpha"])
        f1.setdefault((row["arm_space"], row["arrival"], alpha, row["policy"]), []).append(float(row["f1"]))
    out["main_final_f1"] = {"|".join(map(str, k)): {p: float(np.mean(f1[(*k, p)])) for p in
                            ("CLUB", "SCLUB", "LC-CLUB-L_C0.5", "LC-CLUB-U_C0.5") if (*k, p) in f1} for k in MAIN}
    out["max_final_f1_club_sclub_all"] = max(float(np.mean(v)) for k, v in f1.items() if k[3] in ("CLUB", "SCLUB"))
    print(f"LC-CLUB-L vs best external baseline: {100 * out['reduction_vs_best_mean_all']:.5f}% mean reduction, "
          f"{out['settings_where_lcl_beats_all_four']}/{len(sid)} settings won.")
    (args.evidence / "headline_numbers.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
