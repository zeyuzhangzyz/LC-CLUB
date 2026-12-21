# Pairwise provisional pools (LC-CLUB-L + pairwise pools)

Paper: rows "+ pairwise pools" of Tables 2 and 3 (Section 7.2) and of Table 25 (Appendix C.10); the
rule is defined in Appendix C.7 and analysed in Appendix A.9. The policy is
`extensions/core/pairwise.py` (`LC-CLUB-L-PW`): certification and certified pools are those of
LC-CLUB-L; before certification an agent acts by LinUCB on its own records plus those of the agents
that passed the pairwise test. Its tuned rows (Tables 4 and 26) come from `../compass_search`.

All commands run from the repository root.

Quick check (seconds; the numbers are not those of the paper):

```bash
python -m extensions.pairwise_pools.cases runs/quick/pw/cases --reference
python -m extensions.core.run runs/quick/pw/cases/main.json runs/quick/pw/main --users 40 --rounds 200000 --workers 4
python -m extensions.pairwise_pools.render runs/quick/pw/main --out outputs/quick/pairwise_pools
```

Full version (30 + 30 cases at u = 1000 or 200, T = 1e8; about 2.5 CPU hours per main-setting
case, more with `--reference`, which adds LC-CLUB-L to each case for the paired reductions of
Appendix C.7; roughly 150 CPU hours in all, approximate):

```bash
python -m extensions.pairwise_pools.cases runs/pw/cases --reference
python -m extensions.core.run runs/pw/cases/main.json runs/pw/main --workers 8
python -m extensions.core.run runs/pw/cases/pllm.json runs/pw/pllm --workers 8   # needs data/pllm_catalog.npz
python -m extensions.pairwise_pools.render runs/pw/main runs/pw/pllm --out outputs/extensions/pairwise_pools
```

The renderer writes `main/main_rows.tex` (final regret, last-1M increment and pair F1 in the column
layout of Tables 2 and 3) and `pllm/pllm_rows.tex` (the layout of Table 25), and prints the provisional
links across clusters and, with `--reference`, the paired change against LC-CLUB-L.
