# Theorem 3's configuration where its count is reached

Paper: Table 21 (Appendix C.6, paragraph "The theorem's configuration where its count is reached").
A small instance satisfying Assumption 3: u = 10, two clusters theta = +e1 / -e1 (gamma = 2),
d = K = 5, centers uniform on the unit sphere of the last four coordinates plus N(0, I), Gaussian
rewards with SD 1, T = 2e9, uniform and Zipf 1 arrivals, seeds 410-414. `regime.py` runs, on the
same streams, LC-CLUB-L with every constant of Theorem 3 (count 82.5M), personal LinUCB with the
same ridge and coefficient, and LC-CLUB-L of `lcclub` with Eq. (12).

Quick check (seconds; nobody reaches the theorem's count at this horizon):

```bash
python -m extensions.theorem_regime.regime cases runs/quick/tr.json
python -m extensions.theorem_regime.regime run runs/quick/tr.json runs/quick/tr --rounds 400000 --block 10000 --workers 4
python -m extensions.theorem_regime.render runs/quick/tr outputs/quick/theorem_regime
```

For the full run, replace `runs/quick/` with `runs/` and `outputs/quick/` with
`outputs/extensions/`. Omit `--rounds` and `--block` (10 cases of 2e9 rounds; about 4 CPU hours
each, approximate).
