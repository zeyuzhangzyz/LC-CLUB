import math

import numpy as np
import pytest

from lcclub.certification import count_radius, empirical_schedule
from lcclub.environment import Source
from lcclub.policies import Policy, policy_specs
from tests.test_policies import config


PARAMS = dict(coefficient=.5, noise_bound=.1, d=5, lambda_proxy=.075,
              ridge=1., norm_bound=1.)


def empirical_config(**kwargs):
    result = config(arms=20, **kwargs)
    result.pop('q_grid')
    result['certification'] = dict(rule='empirical_count_radius',
                                   coefficients=[.5, .6], moment_factor=.5,
                                   ridge=1., norm_bound=1.)
    return result


@pytest.mark.parametrize('coefficient,prefix,expected', [
    (.5, 0, 111), (.5, 1, 332), (.6, 0, 127), (.6, 1, 380),
])
def test_empirical_first_crossing_uses_fractional_effective_count(coefficient, prefix, expected):
    parameters = dict(PARAMS, coefficient=coefficient)
    spec = empirical_schedule(parameters, prefix, 20, .8)
    scale = math.log(20) if prefix else 1.
    assert spec['admission_own_count'] == expected
    assert count_radius(expected / scale, parameters) < .2
    assert all(count_radius(n / scale, parameters) >= .2 for n in range(expected))
    assert spec['certification_increment'] == pytest.approx(1. / scale)


def test_no_double_rounding_and_small_k():
    uniform = empirical_schedule(PARAMS, 0, 20, .8)['admission_own_count']
    linucb = empirical_schedule(PARAMS, 1, 20, .8)['admission_own_count']
    assert linucb != math.ceil(uniform * math.log(20))
    n = empirical_schedule(PARAMS, 1, 2, .8)['admission_own_count']
    brute = next(n for n in range(1, 1000) if count_radius(n / math.log(2), PARAMS) < .2)
    assert n == brute < uniform
    with pytest.raises(ValueError, match='K >= 2'):
        empirical_schedule(PARAMS, 1, 1, .8)


def test_formula_dispatch_uses_theoretical_uniclub_prefix():
    cfg = empirical_config(rounds=200000, users=50)
    source = Source(cfg, 0., 10)
    specs = policy_specs(cfg, source)
    assert len(specs) == 9
    assert len({s['policy_id'] for s in specs}) == 9
    old = policy_specs(config(rounds=200000, users=50), source)
    for method in ('CLUB', 'SCLUB', 'LinUCB', 'Oracle'):
        current = next(s for s in specs if s['method'] == method)
        assert {k: v for k, v in current.items() if k != 'policy_id'} == next(
            s for s in old if s['method'] == method)
    uniclub = next(s for s in specs if s['method'] == 'UniCLUB')
    assert uniclub['exploration_rounds'] == 36846888 > cfg['rounds']
    for spec in (s for s in specs if s['kind'] == 'ac'):
        assert spec['radius_parameters']['lambda_proxy'] == pytest.approx(.075)
        assert spec['radius_parameters']['noise_bound'] == .1


@pytest.mark.parametrize('prefix', [0, 1])
def test_empirical_admission_matches_direct_radius_gate_every_own_round(prefix):
    cfg = empirical_config(rounds=2 * (380 + 2))
    source = Source(cfg, 0., 10)
    source.users = np.tile([0, 1], cfg['rounds'] // 2)
    method = ['LC-CLUB-U', 'LC-CLUB-L'][prefix]
    spec = next(s for s in policy_specs(cfg, source)
                if s['method'] == method and s['radius_parameters']['coefficient'] == .5)
    policy = Policy(spec, source)
    counts = np.zeros(source.n, dtype=int)
    expected_admitted = np.zeros(source.n, dtype=bool)
    for start, batch in source.batches():
        for offset, user in enumerate(batch[-1]):
            counts[user] += 1
            policy.step(tuple(a[offset:offset+1] for a in batch), start + offset)
            effective = counts[user] / math.log(20) if prefix else counts[user]
            expected_admitted[user] = count_radius(effective, PARAMS) < .2
            np.testing.assert_array_equal(policy.state['admitted'], expected_admitted)
            np.testing.assert_array_equal(policy.state['counts'], counts)
            np.testing.assert_array_equal(policy.state['shared_count'],
                                          np.where(expected_admitted, counts, 0))
    target = spec['admission_own_count']
    np.testing.assert_array_equal(policy.state['admission_count'][:2], target)
    np.testing.assert_array_equal(policy.state['admission_time'][:2], [2*target-1, 2*target])
    np.testing.assert_array_equal(policy.uniform_counts,
                                  np.minimum(counts, target) if not prefix else 0)
    assert policy.metrics()['radius_parameters'] == spec['radius_parameters']
