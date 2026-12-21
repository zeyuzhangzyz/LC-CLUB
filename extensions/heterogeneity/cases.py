"""Within-cluster heterogeneity (Table 24).

    python -m extensions.heterogeneity.cases OUT.json

Raw sphere, Gaussian rewards, u = 250, T = 2.5e7, arrivals Zipf 0 and Zipf 1, seeds 210-214. Agent i of
cluster j has theta_i = theta^j + eps r_i v_i (v_i uniform on the unit sphere of R^d, r_i uniform on
[0, 1], one realization per seed shared across eps), eps in {0, 0.01, 0.025, 0.05}. LinUCB and
LC-CLUB-L (C = 1/2, gap input: the gap between the cluster representatives) share all streams.
"""
import json
import sys
from pathlib import Path

ARRIVALS = ("zipf_0", "zipf_1")
SEEDS = (210, 211, 212, 213, 214)
EPSILONS = (0., .01, .025, .05)
POLICIES = [dict(id="LinUCB", family="LinUCB"), dict(id="LC-CLUB-L_C0.5", family="LC-CLUB-L", coefficient=.5)]


def cases():
    return [dict(id=f"het-unit_sphere-{a}-{s}-eps{e:g}", space="unit_sphere", arrival=a, seed=s, users=250,
                 rounds=25_000_000, epsilon=e, policies=POLICIES)
            for a in ARRIVALS for e in EPSILONS for s in SEEDS]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases(), indent=1) + "\n")
    print(f"{sys.argv[1]}: {len(cases())} cases")
