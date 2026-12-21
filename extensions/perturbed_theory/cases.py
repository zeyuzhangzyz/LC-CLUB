"""Gaussian-perturbed contexts: Theorem 3's configuration and conservative diversity inputs (Table 20).

    python -m extensions.perturbed_theory.cases OUT.json

60 cases (arrivals Zipf 0, Zipf 1 and Sine, seeds 10-14, u = 1000, T = 1e8), one policy each:
the theorem's configuration (its count exceeds T, so it is personal LinUCB with the theorem's ridge
and coefficient), and LC-CLUB-L with Eq. (12) at C = 1/2 and lambda_hat, 0.75 lambda_hat, 0.5 lambda_hat.
"""
import json
import sys
from pathlib import Path

ARRIVALS = ("zipf_0", "zipf_1", "sine")
SEEDS = (10, 11, 12, 13, 14)
POLICIES = [dict(id="theorem", family="theorem"),
            dict(id="LC-CLUB-L_C0.5", family="LC-CLUB-L", coefficient=.5),
            dict(id="LC-CLUB-L_C0.5_div0.75", family="LC-CLUB-L", coefficient=.5, diversity=.75),
            dict(id="LC-CLUB-L_C0.5_div0.5", family="LC-CLUB-L", coefficient=.5, diversity=.5)]


def cases():
    return [dict(id=f"perturbed-{arrival}-{seed}-{p['id']}", space="perturbed_h2a4", arrival=arrival, seed=seed,
                 users=1000, rounds=100_000_000, policies=[p])
            for arrival in ARRIVALS for seed in SEEDS for p in POLICIES]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases(), indent=1) + "\n")
    print(f"{sys.argv[1]}: {len(cases())} cases")
