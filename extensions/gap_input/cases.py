"""Gap input as a lower bound at the tuned constants (Table 23).

    python -m extensions.gap_input.cases OUT.json

Six main settings, seeds 10-14, u = 1000, T = 1e8. LC-CLUB-L at the fifteen-configuration selections
of the compass search (C = 0.0625 on the raw sphere, 0.037163 in the constructed space) receives a
gap input of gamma, gamma/2 and gamma/4; one LinUCB case per (setting, seed) is the reference.
"""
import json
import sys
from pathlib import Path

SPACES = {"unit_sphere": .0625, "constructed_h2a4b4": .037163}
ARRIVALS = ("zipf_0", "zipf_1", "sine")
SEEDS = (10, 11, 12, 13, 14)
MULTIPLIERS = (1., .5, .25)


def cases():
    out = []
    for space, c in SPACES.items():
        for arrival in ARRIVALS:
            for seed in SEEDS:
                common = dict(space=space, arrival=arrival, seed=seed, users=1000, rounds=100_000_000)
                out.append(dict(id=f"gap-{space}-{arrival}-{seed}-LinUCB",
                                policies=[dict(id="LinUCB", family="LinUCB")], **common))
                for g in MULTIPLIERS:
                    pid = f"LC-CLUB-L_C{c:g}_g{g:g}"
                    out.append(dict(id=f"gap-{space}-{arrival}-{seed}-{pid}", policies=[
                        dict(id=pid, family="LC-CLUB-L", coefficient=c, gap_multiplier=g)], **common))
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases(), indent=1) + "\n")
    print(f"{sys.argv[1]}: {len(cases())} cases")
