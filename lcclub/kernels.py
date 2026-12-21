import numpy as np
from numba import njit
from lcclub import workspace
from lcclub.shared_pools import admitted_owners
from lcclub.baselines.kernels import ac_online as ac
from lcclub.baselines.kernels.binary_protocol import observe_reward, repo_beta
from .shared_pools import (add_observation_to_distinct_pools, materialize_pools,
                           refresh_identical_pools, split_groups_after_admission)


@njit(cache=True, nogil=True)
def ac_loop(X, means, noise, choices, users, V, inv, b, counts, Bcounts, hats,
            admitted, admission_time, admission_count, adj, shared_V, shared_b,
            shared_count, pool_V, pool_inv, pool_b, pool_count,
            admission_own_count, prefix_policy, gamma, start, uniform_counts, pre_regret,
            admission_hats, snapshot_grid, snapshot_hats, snapshot_eigen, actions, reward_mode=0,
            pool_owner=None, regret_trace=None, pooling_mode=1):
    # pooling_mode 1: Full-history pooling; 0: Clean pooling (only records after certification).
    regret = 0.
    scores, estimate, xx, xy, work = workspace.allocate(X.shape[1], b.shape[1])
    recipients = admitted_owners(admitted, pool_owner)
    for offset in range(len(users)):
        tau, user = start + offset + 1, users[offset]
        was_admitted = admitted[user]
        if pool_owner is not None and was_admitted:
            owner = pool_owner[user]
            np.dot(pool_inv[owner], pool_b[owner], estimate)
            beta = repo_beta(pool_count[owner], tau, b.shape[1])
            arm = workspace.choose_arm(X[offset], pool_inv[owner], estimate, beta, scores)
            uniform = False
        elif not was_admitted and prefix_policy == 1:
            beta = repo_beta(counts[user], tau, b.shape[1])
            arm = workspace.choose_arm(X[offset], inv[user], hats[user], beta, scores)
            uniform = False
        else:
            arm, uniform = ac._choose_action(
                X[offset], user, tau, admission_own_count, prefix_policy, choices[offset],
                inv, b, counts, hats, admitted, pool_inv, pool_b, pool_count)
        if actions.size:
            actions[offset] = arm
        uniform_counts[user] += int(uniform)
        loss = np.max(means[offset]) - means[offset, arm]
        regret += loss
        if regret_trace is not None:
            regret_trace[offset] = regret
        
        if not was_admitted:
            pre_regret[user] += loss
        x = X[offset, arm]
        reward = observe_reward(means[offset, arm], noise[offset], reward_mode)
        workspace.fill_observation(x, reward, xx, xy)
        workspace.update_private_statistics(user, x, xx, xy, V, inv, b, counts, hats, Bcounts, work)
        for j in range(len(snapshot_grid)):
            if counts[user] == snapshot_grid[j]:
                snapshot_hats[user, j] = hats[user]
                snapshot_eigen[user, j] = np.linalg.eigvalsh(V[user] - np.eye(b.shape[1]))[0]
        if was_admitted:
            if pool_owner is None:
                ac._add_observation_to_shared_pools(
                    user, x, xx, xy, adj, shared_V, shared_b, shared_count,
                    pool_V, pool_inv, pool_b, pool_count)
            else:
                add_observation_to_distinct_pools(
                    user, x, xx, xy, adj, pool_owner, shared_V, shared_b, shared_count,
                    pool_V, pool_inv, pool_b, pool_count, recipients, work)
        elif counts[user] >= admission_own_count:
            admission_hats[user] = hats[user]
            if pool_owner is not None:
                materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
            ac._admit(user, tau, gamma, V, b, counts, hats, admitted,
                      admission_time, admission_count, adj, shared_V, shared_b,
                      shared_count, pool_V, pool_inv, pool_b, pool_count, pooling_mode)
            if pool_owner is not None:
                split_groups_after_admission(user, adj, pool_owner)
                recipients = admitted_owners(admitted, pool_owner)
        if pool_owner is not None and (tau & (tau - 1)) == 0:
            refresh_identical_pools(admitted, adj, pool_owner,
                                    pool_V, pool_inv, pool_b, pool_count)
            recipients = admitted_owners(admitted, pool_owner)
    if pool_owner is not None:
        materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
    return regret


@njit(cache=True, nogil=True)
def ac_loop_global(X, means, noise, choices, users, V, inv, b, counts, Bcounts, hats,
            admitted, admission_time, admission_count, adj, shared_V, shared_b,
            shared_count, pool_V, pool_inv, pool_b, pool_count,
            admission_own_count, prefix_policy, gamma, start, uniform_counts, pre_regret,
            admission_hats, snapshot_grid, snapshot_hats, snapshot_eigen, actions, reward_mode=0,
            pool_owner=None, regret_trace=None, reached=None):
    
    regret = 0.
    scores, estimate, xx, xy, work = workspace.allocate(X.shape[1], b.shape[1])
    recipients = admitted_owners(admitted, pool_owner)
    for offset in range(len(users)):
        tau, user = start + offset + 1, users[offset]
        was_admitted = admitted[user]
        if pool_owner is not None and was_admitted:
            owner = pool_owner[user]
            np.dot(pool_inv[owner], pool_b[owner], estimate)
            beta = repo_beta(pool_count[owner], tau, b.shape[1])
            arm = workspace.choose_arm(X[offset], pool_inv[owner], estimate, beta, scores)
            uniform = False
        elif not was_admitted and prefix_policy == 1:
            beta = repo_beta(counts[user], tau, b.shape[1])
            arm = workspace.choose_arm(X[offset], inv[user], hats[user], beta, scores)
            uniform = False
        else:
            arm, uniform = ac._choose_action(
                X[offset], user, tau, admission_own_count, prefix_policy, choices[offset],
                inv, b, counts, hats, admitted, pool_inv, pool_b, pool_count)
        if actions.size:
            actions[offset] = arm
        uniform_counts[user] += int(uniform)
        loss = np.max(means[offset]) - means[offset, arm]
        regret += loss
        if regret_trace is not None:
            regret_trace[offset] = regret
        
        if not was_admitted:
            pre_regret[user] += loss
        x = X[offset, arm]
        reward = observe_reward(means[offset, arm], noise[offset], reward_mode)
        workspace.fill_observation(x, reward, xx, xy)
        workspace.update_private_statistics(user, x, xx, xy, V, inv, b, counts, hats, Bcounts, work)
        for j in range(len(snapshot_grid)):
            if counts[user] == snapshot_grid[j]:
                snapshot_hats[user, j] = hats[user]
                snapshot_eigen[user, j] = np.linalg.eigvalsh(V[user] - np.eye(b.shape[1]))[0]
        if was_admitted:
            if pool_owner is None:
                ac._add_observation_to_shared_pools(
                    user, x, xx, xy, adj, shared_V, shared_b, shared_count,
                    pool_V, pool_inv, pool_b, pool_count)
            else:
                add_observation_to_distinct_pools(
                    user, x, xx, xy, adj, pool_owner, shared_V, shared_b, shared_count,
                    pool_V, pool_inv, pool_b, pool_count, recipients, work)
        elif counts[user] == admission_own_count:
            # Global gate: nobody is admitted until every agent reaches the count;
            # then all agents are admitted in index order in this round.
            reached[0] += 1
            if reached[0] == b.shape[0]:
                for i in range(b.shape[0]):
                    admission_hats[i] = hats[i]
                    if pool_owner is not None:
                        materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
                    ac._admit(i, tau, gamma, V, b, counts, hats, admitted,
                              admission_time, admission_count, adj, shared_V, shared_b,
                              shared_count, pool_V, pool_inv, pool_b, pool_count, 1)
                    if pool_owner is not None:
                        split_groups_after_admission(i, adj, pool_owner)
                if pool_owner is not None:
                    recipients = admitted_owners(admitted, pool_owner)
        if pool_owner is not None and (tau & (tau - 1)) == 0:
            refresh_identical_pools(admitted, adj, pool_owner,
                                    pool_V, pool_inv, pool_b, pool_count)
            recipients = admitted_owners(admitted, pool_owner)
    if pool_owner is not None:
        materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
    return regret


@njit(cache=True)
def _phase_reset(stage, tau, prefix_policy, stage_gammas, stage_counts, V, b, counts, hats,
                 admitted, admission_time, admission_count, adj, shared_V, shared_b, shared_count,
                 pool_V, pool_inv, pool_b, pool_count, pool_owner, uniform_counts, admission_hats,
                 stage_admissions):
    # A new resolution stage starts: discard the certified graph and every shared pool,
    # then admit, in index order, the agents that already meet the new threshold.
    N, d = b.shape
    for i in range(N):
        admitted[i] = False
        for j in range(N):
            adj[i, j] = False
        shared_V[i] = 0.
        shared_b[i] = 0.
        shared_count[i] = 0
        pool_V[i] = np.eye(d)
        pool_inv[i] = np.eye(d)
        pool_b[i] = 0.
        pool_count[i] = 0
        pool_owner[i] = i
    for i in range(N):
        ready = uniform_counts[i] if prefix_policy == 0 else counts[i]
        if ready >= stage_counts[stage]:
            admission_hats[i] = hats[i]
            materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
            ac._admit(i, tau, stage_gammas[stage], V, b, counts, hats, admitted,
                      admission_time, admission_count, adj, shared_V, shared_b,
                      shared_count, pool_V, pool_inv, pool_b, pool_count, 1)
            split_groups_after_admission(i, adj, pool_owner)
            stage_admissions[stage] += 1


@njit(cache=True, nogil=True)
def ac_loop_phase(X, means, noise, choices, users, V, inv, b, counts, Bcounts, hats,
                  admitted, admission_time, admission_count, adj, shared_V, shared_b,
                  shared_count, pool_V, pool_inv, pool_b, pool_count,
                  prefix_policy, stage_starts, stage_gammas, stage_counts, stage, stage_admissions,
                  start, uniform_counts, pre_regret, admission_hats, snapshot_grid, snapshot_hats,
                  snapshot_eigen, actions, reward_mode, pool_owner, regret_trace=None):
    # Unknown-gap LC-CLUB: stage s covers rounds [stage_starts[s], stage_starts[s+1]) and uses
    # resolution stage_gammas[s]. An agent is ready once its uniform count (prefix_policy 0) or
    # its own count (prefix_policy 1) reaches stage_counts[s]; ready agents are admitted with the
    # edge test at stage_gammas[s] and pool their direct neighbors' full histories.
    regret = 0.
    d = b.shape[1]
    scores, estimate, xx, xy, work = workspace.allocate(X.shape[1], b.shape[1])
    recipients = admitted_owners(admitted, pool_owner)
    for offset in range(len(users)):
        tau, user = start + offset + 1, users[offset]
        while stage[0] + 1 < len(stage_starts) and tau >= stage_starts[stage[0] + 1]:
            stage[0] += 1
            _phase_reset(stage[0], tau, prefix_policy, stage_gammas, stage_counts, V, b, counts,
                         hats, admitted, admission_time, admission_count, adj, shared_V, shared_b,
                         shared_count, pool_V, pool_inv, pool_b, pool_count, pool_owner,
                         uniform_counts, admission_hats, stage_admissions)
            recipients = admitted_owners(admitted, pool_owner)
        s = stage[0]
        was_admitted = admitted[user]
        uniform = False
        if was_admitted:
            owner = pool_owner[user]
            np.dot(pool_inv[owner], pool_b[owner], estimate)
            beta = repo_beta(pool_count[owner], tau, d)
            arm = workspace.choose_arm(X[offset], pool_inv[owner], estimate, beta, scores)
        elif prefix_policy == 0:
            arm, uniform = int(choices[offset]), True
        else:
            beta = repo_beta(counts[user], tau, d)
            arm = workspace.choose_arm(X[offset], inv[user], hats[user], beta, scores)
        if actions.size:
            actions[offset] = arm
        uniform_counts[user] += int(uniform)
        loss = np.max(means[offset]) - means[offset, arm]
        regret += loss
        if regret_trace is not None:
            regret_trace[offset] = regret
        if not was_admitted:
            pre_regret[user] += loss
        x = X[offset, arm]
        reward = observe_reward(means[offset, arm], noise[offset], reward_mode)
        workspace.fill_observation(x, reward, xx, xy)
        workspace.update_private_statistics(user, x, xx, xy, V, inv, b, counts, hats, Bcounts, work)
        for j in range(len(snapshot_grid)):
            if counts[user] == snapshot_grid[j]:
                snapshot_hats[user, j] = hats[user]
                snapshot_eigen[user, j] = np.linalg.eigvalsh(V[user] - np.eye(d))[0]
        if was_admitted:
            add_observation_to_distinct_pools(
                user, x, xx, xy, adj, pool_owner, shared_V, shared_b, shared_count,
                pool_V, pool_inv, pool_b, pool_count, recipients, work)
        else:
            ready = uniform_counts[user] if prefix_policy == 0 else counts[user]
            if ready >= stage_counts[s]:
                admission_hats[user] = hats[user]
                materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
                ac._admit(user, tau, stage_gammas[s], V, b, counts, hats, admitted,
                          admission_time, admission_count, adj, shared_V, shared_b,
                          shared_count, pool_V, pool_inv, pool_b, pool_count, 1)
                split_groups_after_admission(user, adj, pool_owner)
                recipients = admitted_owners(admitted, pool_owner)
                stage_admissions[s] += 1
        if (tau & (tau - 1)) == 0:
            refresh_identical_pools(admitted, adj, pool_owner,
                                    pool_V, pool_inv, pool_b, pool_count)
            recipients = admitted_owners(admitted, pool_owner)
    materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
    return regret
