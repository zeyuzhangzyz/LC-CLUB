"""Appendix C.10, Table 25 (120 tasks; rows LinUCB, CLUB, SCLUB and LC-CLUB-L): the PersonalLLM task.

Exact personas with u = 1000 and u = 200, Zipf alpha = 0, 1 and Sine arrivals, seeds 10-14. The rows
"+ pairwise pools" and "Phase-LC-CLUB-L" come from extensions/pairwise_pools and extensions/phase_schedule.
Requires data/pllm_catalog.npz (built by campaigns/make_pllm_catalog.py from the CC-BY-4.0 PersonalLLM
dataset, namkoong-lab/PersonalLLM on Hugging Face)."""
import json
import numpy as np
from common import ROOT, Writer, base, SEEDS

METHODS = ['LinUCB', 'CLUB', 'SCLUB', 'LC-CLUB-L_C0.5']
GROUPS = {'exact1000': 1000, 'exact200': 200}

if not (ROOT / 'data/pllm_catalog.npz').exists():
    raise SystemExit('data/pllm_catalog.npz is missing; build it with campaigns/make_pllm_catalog.py (see README)')
meta = json.loads(str(np.load(ROOT / 'data/pllm_catalog.npz')['meta']))
w = Writer('pllm', 100_000_000)
for group, users in GROUPS.items():
    for arrival in ['zipf_0', 'zipf_1', 'sine']:
        cfg = base('unit_sphere', arrival)
        cfg.pop('preference_centers', None)
        cfg.update(arm_space='pllm', arms=8, d=10, clusters=10, users=users, reward_model='centered_bernoulli',
                   pllm_catalog='data/pllm_catalog.npz', gap=meta['gap'], theta_protocol='fixed',
                   center_norm=1.0, context_variance=0.0, persona_mode='exact')
        cfg['certification'] = dict(cfg['certification'], norm_bound=max(meta['center_norms']))
        for seed in SEEDS:
            for method in METHODS:
                w.add(f'{group}-{arrival}-seed{seed}-{method}', dict(cfg, seeds=[seed], selected_policy_ids=[method]),
                      group=group, space='pllm', arrival=arrival, seed=seed, method=method)
w.close()
