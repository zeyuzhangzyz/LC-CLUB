"""Appendix C.6, Table 19 (60 tasks): Gaussian-perturbed contexts.

Arm centers uniform on the unit sphere of H2+A4 plus N(0, 0.1 I) perturbations, Gaussian rewards,
Zipf alpha = 0, 1 and Sine arrivals, seeds 10-14, the four methods of the table.
"""
from common import Writer, base, SEEDS

METHODS = ['LinUCB', 'CLUB', 'SCLUB', 'LC-CLUB-L_C0.5']

w = Writer('perturbed', 100_000_000)
for arrival in ['zipf_0', 'zipf_1', 'sine']:
    cfg = dict(base('unit_sphere', arrival), arm_space='perturbed_h2a4', center_norm=1.0, context_variance=0.1,
               reward_model='gaussian', reward_sd=1.0)
    for seed in SEEDS:
        for method in METHODS:
            w.add(f'perturbed-perturbed_h2a4-{arrival}-seed{seed}-{method}',
                  dict(cfg, seeds=[seed], selected_policy_ids=[method]),
                  group='perturbed', space='perturbed_h2a4', arrival=arrival, seed=seed, method=method)
w.close()
