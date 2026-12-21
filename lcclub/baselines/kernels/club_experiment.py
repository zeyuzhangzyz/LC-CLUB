from __future__ import annotations

import numpy as np
from numba import njit

from .binary_protocol import observe_reward, repo_beta, stable_argmax, validate_probabilities


@njit(cache=True)
def _radius(count):
    return np.sqrt((1.0 + np.log1p(count)) / (1.0 + count))


@njit(cache=True)
def _ucb_scores(contexts, inverse, theta, beta, quadratic_bonus=0):
    k, d = contexts.shape
    scores = np.empty(k)
    for arm in range(k):
        mean = 0.0
        variance = 0.0
        for row in range(d):
            mean += contexts[arm, row] * theta[row]
            if contexts[arm, row] != 0.0:
                projected = 0.0
                for col in range(d):
                    projected += inverse[row, col] * contexts[arm, col]
                variance += contexts[arm, row] * projected
        width = max(0.0, variance)
        if not quadratic_bonus:
            width = np.sqrt(width)
        scores[arm] = mean + beta * width
    return scores


@njit(cache=True)
def _choose_arm(contexts, inverse, theta, beta, quadratic_bonus=0):
    return stable_argmax(_ucb_scores(contexts, inverse, theta, beta, quadratic_bonus))


@njit(cache=True)
def _rank1(inverse, x):
    projected = inverse @ x
    inverse -= np.outer(projected, projected) / (1.0 + x @ projected)


@njit(cache=True)
def _rebuild_components(adj, V, b, counts, groups, gV, ginv, gb, gc, gs, gtheta):
    
    n, d = b.shape
    eye = np.eye(d)
    seen = np.zeros(n, dtype=np.bool_)
    groups[:] = -1
    gs[:] = 0
    gc[:] = 0
    gV[:] = 0.0
    ginv[:] = 0.0
    gb[:] = 0.0
    gtheta[:] = 0.0

    component = 0
    for root in range(n):
        if seen[root]:
            continue
        stack = np.empty(n, dtype=np.int64)
        top = 1
        stack[0] = root
        seen[root] = True
        cid = component
        component += 1
        while top > 0:
            top -= 1
            user = stack[top]
            groups[user] = cid
            gs[cid] += 1
            gc[cid] += counts[user]
            gb[cid] += b[user]
            gV[cid] += V[user] - eye
            for neighbour in range(n):
                if adj[user, neighbour] and not seen[neighbour]:
                    seen[neighbour] = True
                    stack[top] = neighbour
                    top += 1
        gV[cid] += eye
        ginv[cid] = np.linalg.inv(gV[cid])
        gtheta[cid] = ginv[cid] @ gb[cid]

    for cid in range(n):
        if gs[cid] == 0:
            gV[cid] = eye
            ginv[cid] = eye


@njit(cache=True)
def _rebuild_components_fast(adj, V, b, counts, groups, gV, ginv, gb, gc, gs, gtheta):
    
    n, d = b.shape
    eye = np.eye(d)
    seen = np.zeros(n, dtype=np.bool_)
    groups[:] = -1
    gs[:] = 0
    gc[:] = 0
    gV[:] = 0.0
    ginv[:] = 0.0
    gb[:] = 0.0
    gtheta[:] = 0.0
    unseen = n
    component = 0
    for root in range(n):
        if seen[root]:
            continue
        stack = np.empty(n, dtype=np.int64)
        top = 1
        stack[0] = root
        seen[root] = True
        unseen -= 1
        cid = component
        component += 1
        while top > 0:
            top -= 1
            user = stack[top]
            groups[user] = cid
            gs[cid] += 1
            gc[cid] += counts[user]
            gb[cid] += b[user]
            gV[cid] += V[user] - eye
            if unseen:
                for neighbour in range(n):
                    if adj[user, neighbour] and not seen[neighbour]:
                        seen[neighbour] = True
                        unseen -= 1
                        stack[top] = neighbour
                        top += 1
        gV[cid] += eye
        ginv[cid] = np.linalg.inv(gV[cid])
        gtheta[cid] = ginv[cid] @ gb[cid]
    for cid in range(n):
        if gs[cid] == 0:
            gV[cid] = eye
            ginv[cid] = eye


@njit(cache=True)
def _uniclub_radius(count, n, d, lambda_x, delta, L):
    return (np.sqrt(2.0 * np.log(n / delta)
                    + d * np.log1p(count * L * L / d)) + 1.0) / np.sqrt(1.0 + count * lambda_x / 2.0)


@njit(cache=True)
def _prune_edges(user, alpha, adj, hats, counts, lambda_x=0., delta=.05, L=1., test_unseen=0):
    # test_unseen 0 skips neighbours without observations; 1 tests them with width alpha
    # (CB at T = 0), as in Algorithm 1 of Gentile et al. (2014).
    n = len(counts)
    changed = False
    for neighbour in range(n):
        if neighbour == user or not adj[user, neighbour]:
            continue
        if lambda_x == 0. and counts[neighbour] == 0 and not test_unseen:
            continue
        distance = 0.0
        for coordinate in range(hats.shape[1]):
            difference = hats[user, coordinate] - hats[neighbour, coordinate]
            distance += difference * difference
        if lambda_x > 0.:
            d = hats.shape[1]
            limit = (_uniclub_radius(counts[user], n, d, lambda_x, delta, L)
                     + _uniclub_radius(counts[neighbour], n, d, lambda_x, delta, L))
        else:
            limit = alpha * (_radius(counts[user]) + _radius(counts[neighbour]))
        if distance > limit * limit:
            adj[user, neighbour] = False
            adj[neighbour, user] = False
            changed = True
    return changed


@njit(cache=True, nogil=True)
def kernel(X, means, noise, choices, users, V, inv, b, counts, Bcounts,
           hats, groups, gV, ginv, gb, gc, gs, gtheta, adj, q, beta,
           alpha, global_start, beta_mode=2, reward_mode=0, quadratic_bonus=0,
           exploration_rounds=-1, lambda_x=0., delta=.05, L=1.,
           regret_trace=None, actions=None, test_unseen=0):
    regret = 0.0
    prefix_regret = 0.0
    forced = 0
    reward_sum = 0.0
    reward_sq_sum = 0.0
    beta_sum = 0.0
    for offset in range(len(users)):
        tau = global_start + offset + 1
        user = users[offset]
        group = groups[user]
        in_prefix = tau <= exploration_rounds if exploration_rounds >= 0 else counts[user] < q
        if in_prefix:
            arm = int(choices[offset])
            selected_beta = 0.0
            forced += 1
        else:
            selected_beta = beta
            if beta_mode == 1:
                dimension = gtheta.shape[1]
                selected_beta = beta * np.sqrt(
                    dimension * np.log1p(gc[group] / dimension)
                    + 4.0 * np.log(tau + 1.0) + np.log(2.0)
                ) + 1.0
            elif beta_mode == 2:
                selected_beta = repo_beta(gc[group], tau, gtheta.shape[1])
            arm = _choose_arm(X[offset], ginv[group], gtheta[group],
                               selected_beta, quadratic_bonus)
            beta_sum += selected_beta

        instantaneous_regret = np.max(means[offset]) - means[offset, arm]
        regret += instantaneous_regret
        if regret_trace is not None:
            regret_trace[offset] = regret
        if actions is not None:
            actions[offset] = arm
        if in_prefix:
            prefix_regret += instantaneous_regret
        reward = observe_reward(means[offset, arm], noise[offset], reward_mode)
        reward_sum += reward
        reward_sq_sum += reward * reward

        x = X[offset, arm]
        V[user] += np.outer(x, x)
        b[user] += x * reward
        counts[user] += 1
        _rank1(inv[user], x)
        hats[user] = inv[user] @ b[user]
        if x.shape[0] >= 10 and np.sum(x[6:] ** 2) > 0.4:
            Bcounts[user] += 1

        
        gV[group] += np.outer(x, x)
        gb[group] += x * reward
        gc[group] += 1
        _rank1(ginv[group], x)
        gtheta[group] = ginv[group] @ gb[group]

        if _prune_edges(user, alpha, adj, hats, counts, lambda_x, delta, L, test_unseen):
            _rebuild_components_fast(adj, V, b, counts, groups, gV, ginv, gb, gc, gs, gtheta)

    return regret, prefix_regret, forced, reward_sum, reward_sq_sum, beta_sum


FIELDS = ('V', 'inv', 'b', 'counts', 'Bcounts', 'hats', 'groups',
          'gV', 'ginv', 'gb', 'gc', 'gs', 'gtheta', 'adj')


def new_state(N=100, d=10):
    eye = np.eye(d)
    V = np.repeat(eye[None], N, axis=0)
    adj = np.ones((N, N), dtype=np.bool_)
    return dict(
        V=V,
        inv=V.copy(),
        b=np.zeros((N, d)),
        counts=np.zeros(N, dtype=np.int64),
        Bcounts=np.zeros(N, dtype=np.int64),
        hats=np.zeros((N, d)),
        groups=np.zeros(N, dtype=np.int64),
        gV=V.copy(),
        ginv=V.copy(),
        gb=np.zeros((N, d)),
        gc=np.zeros(N, dtype=np.int64),
        gs=np.zeros(N, dtype=np.int64),
        gtheta=np.zeros((N, d)),
        adj=adj,
    )


def run_kernel(X, means, noise, choices, users, st, q=0, beta=.5,
               alpha=1., start=0, beta_mode=2, reward_mode=0,
               quadratic_bonus=0, exploration_rounds=None, lambda_x=0., delta=.05, L=1.,
               regret_trace=None, actions=None, test_unseen=0):
    if exploration_rounds is not None:
        if (not isinstance(exploration_rounds, int) or exploration_rounds < 0
                or q != 0 or not np.isfinite(lambda_x) or lambda_x <= 0
                or not np.isfinite(L) or L <= 0 or not 0 < delta < 1):
            raise ValueError('invalid UniCLUB prefix or calibration')
    elif lambda_x != 0.:
        raise ValueError('UniCLUB edge radius requires an explicit calendar prefix')
    if reward_mode == 1:
        validate_probabilities(means)
        if np.any(noise < 0.) or np.any(noise >= 1.) or not np.all(np.isfinite(noise)):
            raise ValueError('Bernoulli random draws must be finite uniforms in [0,1)')
    if st['gs'].sum() == 0:
        st['gs'][0] = len(st['groups'])
        st['gV'][0] = np.eye(st['b'].shape[1])
        st['ginv'][0] = np.eye(st['b'].shape[1])
    values = kernel(X, means, noise, choices, users,
                    *(st[key] for key in FIELDS), q, beta, alpha, start,
                    beta_mode, reward_mode, quadratic_bonus,
                    -1 if exploration_rounds is None else exploration_rounds, lambda_x, delta, L,
                    regret_trace, actions, test_unseen)
    return dict(zip(('regret', 'prefix_regret', 'forced', 'reward_sum',
                     'reward_sq_sum', 'beta_sum'), values))


def audit(st, atol=2e-8):
    N, d = st['b'].shape
    eye = np.repeat(np.eye(d)[None], N, axis=0)
    np.testing.assert_allclose(st['inv'] @ st['V'], eye, atol=atol, rtol=atol)
    np.testing.assert_allclose(np.einsum('nij,nj->ni', st['inv'], st['b']), st['hats'], atol=atol, rtol=atol)
    np.testing.assert_array_equal(st['adj'], st['adj'].T)
    assert st['gs'].sum() == N
    for group in range(N):
        members = st['groups'] == group
        assert st['gs'][group] == members.sum()
        if not members.any():
            continue
        target = np.eye(d) + np.sum(st['V'][members] - np.eye(d), axis=0)
        np.testing.assert_allclose(st['gV'][group], target, atol=atol, rtol=atol)
        np.testing.assert_allclose(st['gb'][group], st['b'][members].sum(axis=0), atol=atol, rtol=atol)
        assert st['gc'][group] == st['counts'][members].sum()
        np.testing.assert_allclose(st['ginv'][group] @ st['gV'][group], np.eye(d), atol=atol, rtol=atol)
        np.testing.assert_allclose(st['gtheta'][group], st['ginv'][group] @ st['gb'][group], atol=atol, rtol=atol)
