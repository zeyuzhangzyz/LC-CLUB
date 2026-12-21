import numpy as np
import pytest

from lcclub.baselines.readable import environment as reference
from lcclub.baselines.readable.ac_uniclub import ACUniCLUB
from lcclub.baselines.readable.club import CLUB
from lcclub.baselines.readable.sclub import SCLUB
from lcclub.baselines.readable.uniclub import UniCLUB
from lcclub.environment import Source, context_envelope
from lcclub.policies import Policy, policy_specs
from tests.test_two_spaces import two_space_config


def unit_sphere_config(**updates):
    cfg = two_space_config('unit_sphere', reward_model='gaussian', reward_sd=1.)
    cfg['certification'] = dict(cfg['certification'], coefficients=[.5])
    cfg.update(updates)
    return cfg


def test_raw_sphere_has_no_intercept_and_reuses_preferences_and_gaussian_drivers():
    cfg = unit_sphere_config()
    source = Source(cfg, 1.5, 10)
    theta, labels, gamma = reference.problem(n_users=100, n_clusters=10)
    np.testing.assert_array_equal(source.theta, theta)
    np.testing.assert_array_equal(source.labels, labels)
    assert source.gamma == gamma
    assert source.lambda_x == .1 and context_envelope(cfg) == 1.
    noise_rng = np.random.default_rng(np.random.SeedSequence(10, spawn_key=(2, 4, 0)))
    matrices = []
    for start, (X, means, noise, _, users) in source.batches():
        raw = np.random.default_rng(np.random.SeedSequence(10, spawn_key=(2, 2, start))).normal(size=X.shape)
        expected = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
        np.testing.assert_array_equal(X, expected)
        assert X.shape[-1] == 10
        np.testing.assert_allclose(np.linalg.norm(X, axis=-1), 1.)
        assert np.all(np.ptp(X.reshape(-1, 10), axis=0) > 1.)
        np.testing.assert_array_equal(means, np.einsum('tkd,td->tk', X, theta[users]))
        np.testing.assert_array_equal(noise, noise_rng.normal(0., 1., len(users)))
        assert means.min() < 0 < means.max()
        assert np.min(means[:, 0] + noise) < 0 and np.max(means[:, 0] + noise) > 1
        matrices.append(X.reshape(-1, 10))
    observations = np.concatenate(matrices)
    np.testing.assert_allclose(observations.T @ observations / len(observations),
                               np.eye(10) / 10, atol=.002)
    for spec in policy_specs(cfg, source):
        if spec['kind'] == 'ac':
            assert spec['radius_parameters']['noise_bound'] == 1.
            assert spec['radius_parameters']['lambda_proxy'] == .05


def test_raw_sphere_rejects_literal_bernoulli_probabilities():
    with pytest.raises(ValueError, match='Bernoulli'):
        Source(unit_sphere_config(reward_model='bernoulli'), 1.5, 10)


@pytest.mark.parametrize('method', ['LinUCB', 'Oracle', 'CLUB', 'SCLUB', 'UniCLUB',
                                     'LC-CLUB-U', 'LC-CLUB-L'])
def test_raw_sphere_gaussian_policies_match_readable_updates(method):
    cfg = unit_sphere_config(rounds=240, block=60, users=20)
    source = Source(cfg, 1.5, 10)
    spec = next(s for s in policy_specs(cfg, source) if s['method'] == method)
    if method.startswith('LC-'):
        spec = dict(method=method, kind='ac', q=5, prefix_policy=int(method.endswith('-L')),
                    gamma=source.gamma)
        policy = Policy(spec, source)
        reference = ACUniCLUB(source.n, source.d, q=policy.spec['admission_own_count'],
                              gamma=source.gamma, prefix='linucb' if method.endswith('-L') else 'uniform')
        fields = ('V', 'b', 'counts', 'hats', 'admitted', 'adj', 'shared_V', 'shared_b', 'shared_count')
    else:
        policy = Policy(spec, source)
        if method == 'CLUB':
            reference = CLUB(source.n, source.d)
        elif method == 'UniCLUB':
            reference = UniCLUB(source.n, source.d, **{k: spec[k] for k in
                                ('exploration_rounds', 'lambda_x', 'delta', 'L')})
        else:
            reference = SCLUB(source.n, source.d,
                               variant={'LinUCB': 'independent', 'Oracle': 'oracle', 'SCLUB': 'paper'}[method],
                               groups=source.labels if method == 'Oracle' else None)
        fields = ('V', 'b', 'counts', 'hats', 'groups', 'gV', 'gb', 'gc', 'gs')
    regret = 0.
    for start, batch in source.batches():
        for j in range(len(batch[-1])):
            one = tuple(a[j:j + 1] for a in batch)
            user, t = int(one[-1][0]), start + j + 1
            arm = reference.recommend(user, one[0][0], t, int(one[3][0]))
            reference.store_info(user, one[0][0, arm], float(one[1][0, arm] + one[2][0]))
            reference.update(user, t)
            regret += float(one[1][0].max() - one[1][0, arm])
            policy.step(one, t - 1)
            for field in fields:
                np.testing.assert_allclose(policy.state[field], getattr(reference, field), atol=1e-9)
    assert policy.regret == pytest.approx(regret)
    if method.startswith('LC-'):
        assert policy.state['admitted'].any()
