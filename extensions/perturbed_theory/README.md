# Gaussian-perturbed contexts: Theorem 3's configuration and conservative inputs

Paper: Table 20 (Appendix C.6, paragraph "Theoretical configuration and conservative inputs").
Arms are centers on the unit sphere of H2+A4 plus N(0, 0.1 I) (arm space `perturbed_h2a4`), the
setting of Table 19, which comes from the `perturbed` campaign. The theorem's configuration
(`TheoremPersonal` in `extensions/core/policies.py`) computes the count of Theorem 3 with
delta = T^-2 and refuses to run unless it exceeds the horizon; it is then personal LinUCB with the
theorem's ridge and coefficient. The other rows are LC-CLUB-L with Eq. (12) at C = 1/2 and the
diversity input lambda_hat, 0.75 lambda_hat and 0.5 lambda_hat.

Quick check:

```bash
python -m extensions.perturbed_theory.cases runs/quick/pt.json
python -m extensions.core.run runs/quick/pt.json runs/quick/pt --users 40 --rounds 50000 --workers 4
python -m extensions.perturbed_theory.render runs/quick/pt outputs/quick/perturbed_theory
```

For the full run, replace `runs/quick/` with `runs/` and `outputs/quick/` with
`outputs/extensions/`. Omit `--users` and `--rounds` (60 cases, u = 1000, T = 1e8; about
1.5 CPU hours per LC-CLUB-L case, roughly 75 CPU hours in all, approximate).
