# Phase-LC-CLUB-L: no gap input

Paper: rows "Phase-LC-CLUB-L" of Tables 2 and 3 (Section 7.2) and of Table 25 (Appendix C.10);
the schedule is Theorem 7 / Appendix A.8, with zeta = 2 and C = 1/2. The policy is
`Phase-LC-CLUB-L` of `lcclub/policies.py` (`phase_specs`); the case files set `phase_alpha = 2`.
Its tuned rows (Tables 4 and 26) come from `../compass_search`.

Quick check (seconds; the numbers are not those of the paper):

```bash
python -m extensions.phase_schedule.cases runs/quick/phase/cases
python -m extensions.core.run runs/quick/phase/cases/main.json runs/quick/phase/main --users 40 --rounds 200000 --workers 4
python -m extensions.phase_schedule.render runs/quick/phase/main --out outputs/quick/phase_schedule
```

Full version (30 + 30 cases at T = 1e8; about 1 CPU hour per case, roughly 60 CPU hours in all,
approximate):

```bash
python -m extensions.phase_schedule.cases runs/phase/cases
python -m extensions.core.run runs/phase/cases/main.json runs/phase/main --workers 8
python -m extensions.core.run runs/phase/cases/pllm.json runs/phase/pllm --workers 8   # needs data/pllm_catalog.npz
python -m extensions.phase_schedule.render runs/phase/main runs/phase/pllm --out outputs/extensions/phase_schedule
```

The renderer writes `main/main_rows.tex` and `pllm/pllm_rows.tex` and prints the final phase and its gap
guess for every setting.
