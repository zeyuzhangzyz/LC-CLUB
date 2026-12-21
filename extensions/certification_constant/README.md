# Sensitivity to the certification constant and the diversity proxy

Paper: Table 22 (Appendix C.8, paragraph "The diversity proxy"), and the runs with u = 100 quoted
in the same paragraph. LC-CLUB-L with C in {0.25, 0.5, 1} and lambda_hat in {lambda_x/4,
lambda_x/2, lambda_x} on the six main settings and the streams of Section 7 (seeds 10-14).

Quick check:

```bash
python -m extensions.certification_constant.cases runs/quick/cc.json
python -m extensions.core.run runs/quick/cc.json runs/quick/cc --users 40 --rounds 50000 --workers 4
python -m extensions.certification_constant.render runs/quick/cc outputs/quick/certification_constant
```

For the full run, replace `runs/quick/` with `runs/` and `outputs/quick/` with
`outputs/extensions/`. Omit `--users` and `--rounds` (120 cases; 270 LC-CLUB-L runs of about
1 CPU hour each, roughly 270 CPU hours, approximate). The 100-agent runs:
`python -m extensions.certification_constant.cases runs/cc100.json --users 100 --arrivals zipf_0,sine`.
