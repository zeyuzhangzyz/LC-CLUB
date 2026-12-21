"""Extra rows of Tables 2, 3 (six main settings) and 25 (PersonalLLM task) for one method.

The main-setting cases are those of Section 7 (u = 1000, T = 1e8, seeds 10-14, raw sphere and
constructed space under Zipf 0, Zipf 1 and Sine arrivals) with a snapshot at 99M for the last-1M
increment; the PersonalLLM cases are the exact-persona groups with u = 1000 and u = 200.
"""
import math

import numpy as np

from .tables import load, mean_se, significant, write

MAIN_SPACES = ("unit_sphere", "constructed_h2a4b4")
MAIN_ARRIVALS = ("zipf_0", "zipf_1", "sine")
PLLM_GROUPS = (("exact1000", 1000), ("exact200", 200))
SEEDS = (10, 11, 12, 13, 14)
T = 100_000_000


def main_cases(label, policies):
    return [dict(id=f"{label}-{space}-{arrival}-{seed}", space=space, arrival=arrival, seed=seed, users=1000,
                 rounds=T, extra_snapshots=[99_000_000], policies=policies)
            for space in MAIN_SPACES for arrival in MAIN_ARRIVALS for seed in SEEDS]


def pllm_cases(label, policies):
    return [dict(id=f"{label}-pllm-{group}-{arrival}-{seed}", space="pllm", pllm_group=group, arrival=arrival,
                 seed=seed, users=users, rounds=T, policies=policies)
            for group, users in PLLM_GROUPS for arrival in MAIN_ARRIVALS for seed in SEEDS]


def pair_f1(row, users, clusters=10):
    """Pair F1 of the final certified (or effective) graph against the true clusters, equal cluster sizes."""
    tp, fp = row.get("edge_TP") or 0, row.get("edge_FP") or 0
    true = clusters * math.comb(users // clusters, 2)
    return 2 * tp / (2 * tp + fp + (true - tp)) if tp else 0.


def collect(results):
    """(space or pllm group, arrival, policy id) -> dict of per-seed lists (regret, last increment, F1)."""
    out = {}
    for data in load(results).values():
        c = data["case"]
        key0 = c.get("pllm_group", c["space"])
        last = max(int(r) for r in data["checkpoints"])
        before = [int(r) for r in data["checkpoints"] if int(r) < last]
        for row in data["results"]:
            entry = out.setdefault((key0, c["arrival"], row["id"]), dict(regret=[], last=[], f1=[], cross=[]))
            entry["regret"].append(row["regret"])
            if before and max(before) >= 0.98 * last:
                prev = data["checkpoints"][str(max(before))][row["id"]]
                entry["last"].append(row["regret"] - prev)
            entry["f1"].append(pair_f1(row, c["users"]))
            entry["cross"].append(row.get("edge_FP") or 0)
    return out


def _mean(values, scale=1.):
    return f"${significant(np.mean(values) / scale)}$" if values else "--"


def render(results, out, label):
    """Write main_rows.tex (one row per space, in the column layout of Tables 2 and 3) and
    pllm_rows.tex (one row in the layout of Table 25), for every policy id found in RESULTS."""
    data = collect(results)
    ids = sorted({k[2] for k in data}, key=lambda pid: (pid != "LC-CLUB-L_C0.5", pid))
    # Use the same labels as the main tables, including the archived phase ID.
    names = {"LC-CLUB-L_C0.5": "LC-CLUB-L", "LC-CLUB-L-PW_C0.5": r"\quad + pairwise pools",
             "Phase-LC-CLUB-L_C0.5": "Phase-LC-CLUB-L", "Phase_a2_C0.5": "Phase-LC-CLUB-L"}
    labels = {pid: names.get(pid, pid.replace("_", r"\_")) for pid in ids}
    lines = [f"% Rows for Tables 2 and 3 ({label}): R_T (x1e3), last-1M increment, final pair F1 (%);",
             "% columns Zipf 0, Zipf 1, Sine for each metric; means over seeds."]
    for space in MAIN_SPACES:
        for pid in ids:
            entries = [data.get((space, a, pid)) for a in MAIN_ARRIVALS]
            if not any(entries):
                continue
            cells = ([_mean(e["regret"], 1e3) if e else "--" for e in entries]
                     + [_mean(e["last"]) if e else "--" for e in entries]
                     + [_mean([100 * f for f in e["f1"]]) if e else "--" for e in entries])
            cross = sum(sum(e["cross"]) for e in entries if e)
            lines.append(f"% {space}, {pid}: certified cross-cluster pairs at T (all runs): {cross}")
            lines.append(f"{labels[pid]} & " + " & ".join(cells) + r" \\")
    if len(lines) > 2:
        write("\n".join(lines) + "\n", out, "main_rows.tex")
    lines = [f"% Row for Table 25 ({label}): final regret (x1e3, mean +- SE over seeds);",
             "% columns exact personas u = 1000 (Zipf 0, Zipf 1, Sine), then u = 200."]
    for pid in ids:
        cells = []
        for group, _ in PLLM_GROUPS:
            for a in MAIN_ARRIVALS:
                e = data.get((group, a, pid))
                if e:
                    m, se = mean_se(np.asarray(e["regret"]) / 1e3)
                    cells.append(f"${significant(m)}\\pm{significant(se)}$")
                else:
                    cells.append("--")
        if any(c != "--" for c in cells):
            lines.append(f"{labels[pid]} & " + " & ".join(cells) + r" \\")
    if len(lines) > 2:
        write("\n".join(lines) + "\n", out, "pllm_rows.tex")
    return data
