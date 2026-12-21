# Within-cluster heterogeneity

Paper: Table 24 (Appendix C.9). Raw sphere, u = 250, T = 2.5e7, Zipf 0 and Zipf 1 arrivals, seeds
210-214. Agent i of cluster j has theta_i = theta^j + eps r_i v_i, with v_i uniform on the unit
sphere of R^d and r_i uniform on [0, 1] from a dedicated random stream (one realization per seed,
shared across eps); eps in {0, 0.01, 0.025, 0.05}. The algorithms receive the gap of the cluster
representatives. LinUCB and LC-CLUB-L (C = 1/2) share all streams within a case.

Quick check:

```bash
python -m extensions.heterogeneity.cases runs/quick/het.json
python -m extensions.core.run runs/quick/het.json runs/quick/het --users 40 --rounds 50000 --workers 4
python -m extensions.heterogeneity.render runs/quick/het outputs/quick/heterogeneity
```

For the full run, replace `runs/quick/` with `runs/` and `outputs/quick/` with
`outputs/extensions/`. Omit `--users` and `--rounds` (40 cases of about 15 CPU minutes,
roughly 10 CPU hours, approximate).
