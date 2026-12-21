import numpy as np
import pytest
from lcclub.environment import Source, problem
from lcclub.policies import Policy, edge_metrics, policy_specs
from lcclub.baselines.readable.ac_uniclub import ACUniCLUB
from lcclub.baselines.readable.club import CLUB
from lcclub.baselines.readable.sclub import SCLUB
from lcclub.baselines.readable.uniclub import UniCLUB
from lcclub.baselines.kernels import ac_online as ac


def config(**kwargs):
    return dict(dict(rounds=160, block=40, users=10, clusters=5, d=5, arms=6,
                     gap=.8, center_norm=.5, context_variance=.1, reward_sd=.1,
                     q_grid=[4], seeds=[10], alphas=[0], workers=1), **kwargs)


def test_parameter_norm_gap_and_context_radius():
    theta, labels = problem()
    np.testing.assert_allclose(np.linalg.norm(theta, axis=1), 1.)
    a, b = np.where(labels[:, None] != labels[None, :])
    np.testing.assert_allclose(np.linalg.norm(theta[a] - theta[b], axis=1), .8)
    source = Source(config(context_variance=0.), 0., 10)
    for _, batch in source.batches():
        np.testing.assert_allclose(np.linalg.norm(batch[0], axis=2), .5)


def test_gaussian_source_pairing_and_no_clipping():
    cfg = config(rounds=4000, block=1000)
    first, second = Source(cfg, 1.5, 10), Source(cfg, 1.5, 10)
    noises, means = [], []
    for (start, batch), (other_start, other) in zip(first.batches(), second.batches()):
        assert start == other_start
        for a, b in zip(batch, other):
            np.testing.assert_array_equal(a, b)
        X, mu, noise, _, users = batch
        np.testing.assert_allclose(mu, np.einsum('tkd,td->tk', X, first.theta[users]))
        means.extend(mu.ravel())
        noises.extend(noise)
    assert min(means) < 0 and max(means) > 1
    assert abs(np.mean(noises)) < .006
    assert .094 < np.std(noises) < .106


@pytest.mark.parametrize('prefix', [0, 1])
def test_uniform_counts_trigger_regret_and_old_kernel_parity(prefix):
    cfg = config(rounds=137, q_grid=[7])
    source = Source(cfg, 1.5, 11)
    spec = dict(method='test', kind='ac', q=7, prefix_policy=prefix, gamma=.8)
    policy, old = Policy(spec, source), ac.new_state(source.n, source.d)
    
    own_threshold = 7 if prefix == 0 else 13
    readable = ACUniCLUB(source.n, source.d, q=own_threshold, gamma=.8, prefix=['uniform', 'linucb'][prefix])
    pre, total = 0., 0.
    for start, batch in source.batches():
        for j in range(len(batch[-1])):
            one = tuple(x[j:j + 1] for x in batch)
            user, t = int(one[-1][0]), start + j + 1
            expected = readable.recommend(user, one[0][0], t, int(one[3][0]))
            was_admitted = readable.admitted[user]
            actions = policy.step(one, t - 1, trace=True)
            assert actions[0] == expected
            loss = float(one[1].max() - one[1][0, expected])
            pre += loss if not was_admitted else 0.
            total += loss
            readable.store_info(user, one[0][0, expected], one[1][0, expected] + one[2][0])
            readable.update(user, t)
            ac.step_batch(old, *one, q=own_threshold, prefix_policy=prefix, admission_mode=0,
                          pooling_mode=1, gamma=.8, reward_mode=0, start=t - 1)
            for key in ac.FIELDS:
                np.testing.assert_allclose(policy.state[key], old[key], atol=1e-10)
            for key in ('V', 'b', 'hats', 'counts', 'adj', 'shared_V', 'shared_b', 'shared_count'):
                np.testing.assert_allclose(policy.state[key], getattr(readable, key), atol=1e-10)
    expected = np.minimum(np.bincount(source.users, minlength=source.n), 7) if prefix == 0 else np.zeros(source.n)
    np.testing.assert_array_equal(policy.uniform_counts, expected)
    assert policy.pre_regret.sum() == pytest.approx(pre)
    assert policy.regret == pytest.approx(total)
    assert pre > 0  
    policy.metrics()


@pytest.mark.parametrize('prefix,arms,q,own_threshold', [
    (0, 20, 50, 50), (1, 20, 50, 150), (1, 6, 7, 13), (1, 2, 7, 5),
])
def test_effective_count_admission_at_exact_local_observation(prefix, arms, q, own_threshold):
    cfg = config(rounds=2 * (own_threshold + 2), arms=arms, q_grid=[q])
    source = Source(cfg, 0., 10)
    
    source.users = np.tile(np.array([0, 1]), own_threshold + 2)
    name = ['LC-CLUB-U', 'LC-CLUB-L'][prefix]
    spec = next(s for s in policy_specs(cfg, source) if s['method'] == name)
    policy = Policy(spec, source, snapshot_grid=[q])
    counts = np.zeros(source.n, dtype=int)
    for start, batch in source.batches():
        for j in range(len(batch[-1])):
            one = tuple(x[j:j + 1] for x in batch)
            user = int(one[-1][0])
            counts[user] += 1
            policy.step(one, start + j)
            np.testing.assert_array_equal(policy.state['counts'], counts)
            np.testing.assert_array_equal(policy.state['admitted'], counts >= own_threshold)
            
            expected_shared = np.where(counts >= own_threshold, counts, 0)
            np.testing.assert_array_equal(policy.state['shared_count'], expected_shared)
    np.testing.assert_array_equal(policy.state['admission_count'][:2], own_threshold)
    np.testing.assert_array_equal(policy.state['admission_time'][:2], [2 * own_threshold - 1, 2 * own_threshold])
    increment = 1. if prefix == 0 else 1. / np.log(arms)
    assert spec['admission_own_count'] == own_threshold
    assert spec['certification_increment'] == pytest.approx(increment)
    assert policy.metrics()['admission_own_count'] == own_threshold
    saved = policy.saved_state()
    np.testing.assert_allclose(saved['certification_counts'], counts * increment)
    assert saved['admission_own_count'] == own_threshold


def test_linucb_log_count_rejects_single_arm():
    cfg = config(arms=1)
    source = Source(cfg, 0., 10)
    with pytest.raises(ValueError, match='K >= 2'):
        Policy(dict(method='LC-CLUB-L', kind='ac', q=7, prefix_policy=1, gamma=.8), source)


@pytest.mark.parametrize('method', ['LinUCB', 'Oracle', 'CLUB', 'SCLUB', 'UniCLUB'])
def test_baseline_gaussian_dispatch_matches_readable_every_round(method):
    cfg = config(rounds=300, block=75)
    source = Source(cfg, 1.5, 12)
    spec = next(x for x in policy_specs(cfg, source) if x['method'] == method)
    policy = Policy(spec, source)
    if method == 'CLUB':
        reference = CLUB(source.n, source.d)
    elif method == 'UniCLUB':
        reference = UniCLUB(source.n, source.d, **{k: spec[k] for k in ('exploration_rounds', 'lambda_x', 'delta', 'L')})
    else:
        reference = SCLUB(source.n, source.d, variant={'LinUCB': 'independent', 'Oracle': 'oracle', 'SCLUB': 'paper'}[method],
                          groups=source.labels if method == 'Oracle' else None)
    regret = 0.
    for start, batch in source.batches():
        for j in range(len(batch[-1])):
            one = tuple(x[j:j + 1] for x in batch)
            user, t = int(one[-1][0]), start + j + 1
            arm = reference.recommend(user, one[0][0], t, int(one[3][0]))
            reference.store_info(user, one[0][0, arm], one[1][0, arm] + one[2][0])
            reference.update(user, t)
            regret += float(one[1].max() - one[1][0, arm])
            policy.step(one, t - 1)
            for key in ('V', 'b', 'hats', 'counts', 'groups', 'gV', 'gb', 'gc', 'gs'):
                np.testing.assert_allclose(policy.state[key], getattr(reference, key), atol=1e-9)
            if method in ('CLUB', 'UniCLUB'):
                np.testing.assert_array_equal(policy.state['adj'], reference.adj)
    assert policy.regret == pytest.approx(regret)
    policy.metrics()


def test_direct_neighborhood_is_not_component_and_full_history_once():
    st = ac.new_state(3, 2)
    for user, estimate in enumerate(([0, 0], [.3, 0], [.6, 0])):
        st['V'][user] = 2 * np.eye(2)
        st['inv'][user] = .5 * np.eye(2)
        st['hats'][user] = estimate
        st['b'][user] = 2 * np.asarray(estimate)
        st['counts'][user] = 1
        ac.admit_user(st, user, user + 1, .8, pooling_mode=1)
    assert st['adj'][0, 1] and st['adj'][1, 2] and not st['adj'][0, 2]
    assert list(st['pool_count']) == [2, 3, 2]
    old = {k: v.copy() for k, v in st.items()}
    ac.admit_user(st, 1, 99, .8, pooling_mode=1)
    for key in ac.FIELDS:
        np.testing.assert_array_equal(old[key], st[key])
    ac.audit(st)


def test_edge_precision_undefined_for_empty_graph():
    assert edge_metrics(np.zeros((4, 4), bool), np.array([0, 0, 1, 1]))['edge_precision'] is None
    edges = np.eye(4, dtype=bool)
    edges[0, 1] = edges[1, 0] = True
    result = edge_metrics(edges, np.array([0, 0, 1, 1]))
    assert result['edge_precision'] == 1 and result['edge_recall'] == .5


def test_output_refuses_overwrite(tmp_path):
    from lcclub.runner import prepare_output
    with pytest.raises(FileExistsError):
        prepare_output(tmp_path, config(), 'test')
