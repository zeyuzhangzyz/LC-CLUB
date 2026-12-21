import json
from pathlib import Path

import numpy as np

from lcclub.environment import Source
from lcclub.policies import Policy, policy_specs

ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = json.loads((ROOT / 'configs' / 'unit_sphere_zipf_0.json').read_text())
    config.pop('recording', None)
    config.pop('selected_policy_ids', None)
    config.update(users=20, rounds=30_000, block=1000, seeds=[10], alphas=[0], clean_pooling=True)
    config['certification'] = dict(config['certification'], coefficients=[.05])
    return config


def test_clean_pooling_shares_only_post_certification_records():
    config = small_config()
    source = Source(config, 0, 10)
    specs = {s['policy_id']: s for s in policy_specs(config, source)}
    full, clean = (Policy(specs[p], source) for p in ('LC-CLUB-L_C0.05', 'LC-CLUB-L-clean_C0.05'))
    assert full.spec['pooling_mode'] == 1 and clean.spec['pooling_mode'] == 0
    for start, batch in source.batches():
        full.step(batch, start)
        clean.step(batch, start)
    # Before its own certification an agent learns from its own records only, so certification
    # times and pre-certification regret do not depend on the pooling rule.
    for key in ('admitted', 'admission_time', 'admission_count'):
        np.testing.assert_array_equal(full.state[key], clean.state[key])
    np.testing.assert_array_equal(full.pre_regret, clean.pre_regret)
    st = clean.state
    assert st['admitted'].sum() >= 10
    np.testing.assert_array_equal(st['shared_count'][st['admitted']],
                                  (st['counts'] - st['admission_count'])[st['admitted']])
    assert full.regret != clean.regret
    for policy in (full, clean):
        policy.metrics()  # audits pooled statistics for the policy's pooling rule
