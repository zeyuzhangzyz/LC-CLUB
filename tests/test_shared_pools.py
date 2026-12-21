import copy
import importlib

import numpy as np
import pytest

from lcclub.baselines.kernels import ac_online as ac
from lcclub.environment import Source
from lcclub.kernels import ac_loop
from lcclub.policies import Policy
from tests.test_policies import config


def helpers():
    return importlib.import_module('lcclub.shared_pools')


def graph_state(n, edges, admitted=None):
    
    state = ac.new_state(n, 2)
    state['admitted'][:] = True if admitted is None else admitted
    for a, b in edges:
        state['adj'][a, b] = state['adj'][b, a] = True
    for user in range(n):
        state['V'][user] = np.eye(2) * 10.
        state['inv'][user] = np.eye(2) / 10.
        state['counts'][user] = 10
        state['b'][user] = [3. * user, 0.]
        state['hats'][user] = state['inv'][user] @ state['b'][user]
        if state['admitted'][user]:
            state['shared_V'][user] = state['V'][user] - np.eye(2)
            state['shared_b'][user] = state['b'][user]
            state['shared_count'][user] = 10
    for user in np.flatnonzero(state['admitted']):
        members = np.flatnonzero(state['adj'][user] | (np.arange(n) == user))
        state['pool_V'][user] = np.eye(2) + state['shared_V'][members].sum(axis=0)
        state['pool_b'][user] = state['shared_b'][members].sum(axis=0)
        state['pool_count'][user] = state['shared_count'][members].sum()
        state['pool_inv'][user] = np.linalg.inv(state['pool_V'][user])
    return state


def pool_arrays(state):
    return tuple(state[key] for key in ('pool_V', 'pool_inv', 'pool_b', 'pool_count'))


def refresh(state, owners):
    helpers().refresh_identical_pools(state['admitted'], state['adj'], owners,
                                     *pool_arrays(state))


def run_loop(state, batch, start, owners, threshold=1, prefix=1, gamma=1.):
    n, d = state['b'].shape
    actions = np.empty(len(batch[-1]), dtype=np.int64)
    regret = ac_loop(*batch, *(state[key] for key in ac.FIELDS), threshold, prefix,
                     gamma, start, np.zeros(n, np.int64), np.zeros(n),
                     np.zeros((n, d)), np.empty(0, np.int64),
                     np.empty((n, 0, d)), np.empty((n, 0)), actions, 0, owners)
    return actions, regret


def single_round(user, reward=.4):
    return (np.array([[[1., 0.]]]), np.array([[0.]]), np.array([reward]),
            np.array([0], np.int64), np.array([user], np.int64))


@pytest.mark.parametrize('user', [1, 3])
def test_clique_with_external_neighbor_keeps_distinct_pools(user):
    
    state = graph_state(4, [(0, 1), (0, 2), (1, 2), (2, 3)])
    reference = copy.deepcopy(state)
    owners = np.arange(4, dtype=np.int64)
    refresh(state, owners)
    np.testing.assert_array_equal(owners, [0, 0, 2, 3])
    x, reward = np.array([.2, -.3]), .7
    helpers().add_observation_to_distinct_pools(
        user, x, np.outer(x, x), x * reward, state['adj'], owners,
        state['shared_V'], state['shared_b'], state['shared_count'], *pool_arrays(state))
    ac.add_observation_to_shared_pools(reference, user, x, reward)
    helpers().materialize_pools(owners, *pool_arrays(state))
    for key in ('shared_V', 'shared_b', 'shared_count', 'pool_V', 'pool_inv', 'pool_b', 'pool_count'):
        np.testing.assert_allclose(state[key], reference[key], atol=1e-12)


def test_path_and_pending_vertices_are_not_merged_as_components():
    state = graph_state(5, [(0, 1), (1, 2)], [True, True, True, False, False])
    owners = np.arange(5, dtype=np.int64)
    refresh(state, owners)
    np.testing.assert_array_equal(owners, [0, 1, 2, 3, 4])


def test_partial_connection_splits_a_cached_group_before_next_power_of_two():
    state = graph_state(3, [(0, 1)], [True, True, False])
    state['V'][2] = state['inv'][2] = np.eye(2)
    state['b'][2] = state['hats'][2] = 0.
    state['counts'][2] = 0
    reference = copy.deepcopy(state)
    owners = np.arange(3, dtype=np.int64)
    refresh(state, owners)
    np.testing.assert_array_equal(owners, [0, 0, 2])
    
    for start, batch in [(4, single_round(2, 1.2)), (5, single_round(1))]:
        actions, regret = run_loop(state, batch, start, owners)
        old_actions, old_regret = run_loop(reference, batch, start, None)
        np.testing.assert_array_equal(actions, old_actions)
        assert regret == old_regret
        for key in ac.FIELDS:
            np.testing.assert_allclose(state[key], reference[key], atol=1e-12)
    np.testing.assert_array_equal(owners, [0, 1, 2])
    np.testing.assert_array_equal(state['adj'], [[False, True, False],
                                               [True, False, True],
                                               [False, True, False]])
    assert not np.array_equal(state['pool_V'][0], state['pool_V'][1])


def test_new_equal_neighbor_waits_until_global_power_of_two_to_join_cache():
    state = graph_state(3, [(0, 1)], [True, True, False])
    state['V'][2] = state['inv'][2] = np.eye(2)
    state['b'][2] = state['hats'][2] = 0.
    state['counts'][2] = 0
    owners = np.arange(3, dtype=np.int64)
    run_loop(state, single_round(0, 0.), 2, owners)
    np.testing.assert_array_equal(owners, [0, 1, 2])  
    run_loop(state, single_round(0, 0.), 3, owners)
    np.testing.assert_array_equal(owners, [0, 0, 2])  
    run_loop(state, single_round(2, .6), 4, owners)
    np.testing.assert_array_equal(owners, [0, 0, 2])  
    for start in (5, 6):
        run_loop(state, single_round(0, 0.), start, owners)
        np.testing.assert_array_equal(owners, [0, 0, 2])
    run_loop(state, single_round(0, 0.), 7, owners)
    np.testing.assert_array_equal(owners, [0, 0, 0])  
    ac.audit(state)


@pytest.mark.parametrize('prefix', [0, 1])
def test_cached_loop_matches_uncompressed_actions_across_irregular_batches(prefix):
    cfg = config(rounds=717, block=717, arms=20, q_grid=[3])
    source = Source(cfg, 1.5, 17)
    policy = Policy(dict(method='test', kind='ac', q=3, prefix_policy=prefix,
                         gamma=source.gamma), source)
    reference = ac.new_state(source.n, source.d)
    _, batch = next(source.batches())
    start, old_regret = 0, 0.
    for length in [3, 2, 60, 7, 128, 5, 512]:
        piece = tuple(array[start:start + length] for array in batch)
        actions = policy.step(piece, start, trace=True)
        expected, regret = run_loop(reference, piece, start, None,
                                    policy.spec['admission_own_count'], prefix, source.gamma)
        old_regret += regret
        np.testing.assert_array_equal(actions, expected)
        for key in ac.FIELDS:
            np.testing.assert_allclose(policy.state[key], reference[key], atol=1e-9)
        start += length
    assert policy.regret == pytest.approx(old_regret, abs=1e-10)
    assert 'pool_owner' in policy.saved_state()
    policy.metrics()

def test_split_preserves_old_class_and_uses_first_matching_edge():
    rng = np.random.default_rng(47619)
    for n in (1, 2, 11, 80):
        for _ in range(24):
            old = rng.integers(0, n, size=n, dtype=np.int64)
            adj = np.zeros((n, n), bool)
            adj[:, -1] = rng.integers(0, 2, size=n)
            expected = [next(j for j in range(i + 1)
                             if old[j] == old[i] and adj[j, -1] == adj[i, -1])
                        for i in range(n)]
            actual = old.copy()
            helpers().split_groups_after_admission(n - 1, adj, actual)
            np.testing.assert_array_equal(actual, expected)


def test_only_certified_representatives_receive_updates():
    admitted = np.array([False, True, True, True, False, True])
    owner = np.array([0, 1, 1, 3, 4, 3], np.int64)
    np.testing.assert_array_equal(helpers().admitted_owners(admitted, owner), [1, 3])
    admitted[0] = True
    np.testing.assert_array_equal(helpers().admitted_owners(admitted, owner), [0, 1, 3])

