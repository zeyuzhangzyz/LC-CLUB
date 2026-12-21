# Gap input as a lower bound

Paper: Table 23 (Appendix C.8, paragraph "The gap input"). LC-CLUB-L at the fifteen-configuration
selections of the compass search (C = 0.0625 on the raw sphere, 0.037163 in the constructed space)
with gap input gamma, gamma/2 and gamma/4 on the six main settings, seeds 10-14, u = 1000, T = 1e8,
and LinUCB on the same streams.

Quick check:

```bash
python -m extensions.gap_input.cases runs/quick/gi.json
python -m extensions.core.run runs/quick/gi.json runs/quick/gi --users 40 --rounds 50000 --workers 4
python -m extensions.gap_input.render runs/quick/gi outputs/quick/gap_input
```

For the full run, replace `runs/quick/` with `runs/` and `outputs/quick/` with
`outputs/extensions/`. Omit `--users` and `--rounds` (120 cases; about 2 CPU hours per
LC-CLUB-L case, roughly 190 CPU hours, approximate).
