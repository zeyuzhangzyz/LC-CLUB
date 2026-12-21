# Archived measurements

Run `python analysis/render_all.py --reference --out outputs/paper` at the repository root.
This regenerates tables and plots from recorded observations. The simulation commands in the
[main README](../README.md) generate new observations.

| Source | What it contains | Output |
|---|---|---|
| `main/` | 15 settings × 5 seeds × 7 policies, 100M rounds each. The 3,701 samples per curve include 99M and 100M. | Figure 1, Figures 3–7, main rows of Tables 2–3, Tables 6–18 and the abstract comparison |
| `pairwise/`, `phase/` | 30 additional default-coefficient runs per method, with the 99M checkpoint | Two extra rows per main table, included in `tables/main.tex` |
| [validation.csv](validation.csv) | Compass search order and validation regret for each seed | Selection at each configuration budget |
| [tuning.csv](tuning.csv) | Selected policy IDs, seed-level regrets and input hashes | Tables 4 and 26 in `tables/main_calibration.tex` and `tables/search_budget.tex`. The renderer prints the independent pairwise search results. |
| `transfer/` | Ten phase transfer runs with the stage schedule and checkpoint maxima | Table 5 in `tables/phase_path.tex` |

## Pairwise pools

Tables 2–3 compare LC-CLUB-L with and without [provisional pairwise pools](../extensions/pairwise_pools/README.md) at C = 0.5. Both use the same certification rule. We report mean final regret (×10³) over seeds 10–14, with 1,000 users and 100M rounds. Reductions use the unrounded means.

| Arm space | Arrivals | LC-CLUB-L | With pairwise pools | Reduction |
|---|---|---:|---:|---:|
| Raw sphere | Uniform | 350.3 | 292.1 | 16.6% |
| Raw sphere | Zipf (α = 1) | 320.4 | 253.9 | 20.8% |
| Raw sphere | Sine | 350.8 | 290.8 | 17.1% |
| Constructed | Uniform | 1116 | 681.4 | 39.0% |
| Constructed | Zipf (α = 1) | 1053 | 464.0 | 55.9% |
| Constructed | Sine | 1116 | 647.6 | 42.0% |

## Tuning and transfer

For each arm space, arrival model and method, [compass search](../extensions/compass_search/README.md) selects the configuration with the lowest mean final regret on validation seeds 110–112. [validation.csv](validation.csv) lists the trials in evaluation order through the largest reported budget for each search. Take the first trials up to the budget, or all available trials if the search converged earlier. Match the minimum to the selected `policy_id` in [tuning.csv](tuning.csv). Both files store unscaled regret.

Tests use seeds 210–214, 250 users and 25M rounds. [Table 4](../README.md#pairwise-pools-and-tuning) transfers the Zipf selections at budget 10 to seeds 310–314, 1,000 users and 100M rounds without retuning. LinUCB stays fixed. LC-CLUB-L and its pairwise variant receive the cluster gap. Phase-LC-CLUB-L does not.

### Search budget

Table 26 reports mean test regret (×10³) under Zipf arrivals (α = 1). Each cell gives **raw sphere / constructed**. The pairwise row uses the LC-CLUB-L coefficient at each budget.

| Method | 5 configurations | 10 configurations | 15 configurations |
|---|---:|---:|---:|
| CLUB | 83.46 / 369.7 | 83.46 / 369.8 | 83.46 / 369.8 |
| SCLUB | 81.30 / 297.7 | 46.83 / 193.3 | 45.82 / 176.0 |
| UniCLUB | 86.34 / 370.6 | 86.34 / 370.1 | 85.88 / 370.1 |
| LC-CLUB-U | 119.8 / 97.34 | 121.6 / 97.28 | 121.6 / 97.28 |
| LC-CLUB-L | 46.06 / 81.34 | 46.06 / 79.34 | 46.06 / 78.27 |
| LC-CLUB-L + pairwise pools | **37.79 / 68.52** | **37.79 / 69.33** | **37.79** / 74.29 |
| Phase-LC-CLUB-L | 39.74 / 73.58 | 38.43 / 70.45 | 38.43 / **70.45** |

### Independent pairwise tuning

Appendix C.11 also applies the same search directly to pairwise pools at budget 10. The table compares both choices of C on the test seeds. In the CSVs, `LC-CLUB-L-PW (own search)` identifies this separate experiment. When the two searches select the same C, both rows refer to the same evaluation.

| Arrivals | Arm space | C from LC-CLUB-L | Regret (×10³) | Independent C | Regret (×10³) |
|---|---|---:|---:|---:|---:|
| Zipf (α = 1) | Raw sphere | 0.0625 | 37.79 | 0.0743 | 37.77 |
| Zipf (α = 1) | Constructed | 0.0526 | 69.33 | 0.0884 | 68.13 |
| Uniform | Raw sphere | 0.0884 | 43.74 | 0.0884 | 43.74 |
| Uniform | Constructed | 0.0625 | 84.30 | 0.0884 | 77.62 |

### Phase transfer

For Table 5, the tracker counts cross-cluster edges every 1,000 rounds. Each range spans
the five per-seed maxima for one stage. See the [compass search guide](../extensions/compass_search/README.md)
for the full commands.
