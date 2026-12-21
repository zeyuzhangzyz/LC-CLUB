"""Section 7 and Appendices C.1-C.5: 15 settings x seeds 10-14 x seven methods (525 tasks)."""
from common import Writer, base, SEEDS, SEVEN

SPACES = ['unit_sphere', 'constructed_h2a4b4', 'augmented_unit_sphere']
ARRIVALS = ['zipf_0', 'zipf_0p5', 'zipf_1', 'zipf_1p5', 'sine']

w = Writer('main', 100_000_000)
for space in SPACES:
    for arrival in ARRIVALS:
        cfg = base(space, arrival)
        for seed in SEEDS:
            for method in SEVEN:
                w.add(f'{space}-{arrival}-seed{seed}-{method}', dict(cfg, seeds=[seed], selected_policy_ids=[method]),
                      space=space, arrival=arrival, seed=seed, method=method)
w.close()
