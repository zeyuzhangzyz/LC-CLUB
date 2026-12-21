"""LC-CLUB-L with pairwise provisional pools before certification (Appendix C.7 of the paper).

Certification, the certified graph and the certified pools are exactly those of the LC-CLUB-L kernel
(``lcclub.kernels.ac_loop``, Full-history pooling with the identical-pool cache). Only agents that are
not yet certified act differently. Such an agent i acts by LinUCB on a provisional pool: its own
records plus the personal records of every agent j for which

    ||hat_theta_i - hat_theta_j|| + rho(n_i) + rho(n_j) < gamma_lb                  (*)

held at an earlier arrival of i (or of j while j was uncertified). rho is the empirical radius of
Eq. (12) at the LC-CLUB-L effective count n / log K, with the constant C of the certification rule;
the rule has no further parameter. If both radii cover the true parameters, (*) gives
||theta_i - theta_j|| < gamma_lb <= gamma, so i and j share a cluster. Provisional edges are
permanent; certified agents act on their certified pool, and provisional pools never enter
certified pools.

mode 1 is the rule above; mode 0 never forms a provisional pool and reproduces LC-CLUB-L exactly
(checked in tests/test_extensions.py).
"""
import math

import numpy as np
from numba import njit

from lcclub import workspace
from lcclub.shared_pools import admitted_owners
from lcclub.baselines.kernels import ac_online as ac
from lcclub.baselines.kernels.binary_protocol import observe_reward, repo_beta
from lcclub.policies import Policy
from lcclub.shared_pools import (add_observation_to_distinct_pools, materialize_pools,
                                 refresh_identical_pools, split_groups_after_admission)

FIELDS = ('padj', 'pV', 'pinv', 'pb', 'pcount', 'rho', 'used', 'first_pool', 'dirty')


@njit(cache=True)
def count_radius(n, coefficient, noise, d, proxy, ridge, norm, scale):
    m = n / scale
    return (coefficient * noise * np.sqrt(d / proxy * (1. + np.log1p(m)) / (1. + m))
            + ridge * norm / (ridge + m * proxy))


@njit(cache=True, nogil=True)
def pairwise_loop(X, means, noise, choices, users, V, inv, b, counts, Bcounts, hats,
                  admitted, admission_time, admission_count, adj, shared_V, shared_b,
                  shared_count, pool_V, pool_inv, pool_b, pool_count,
                  padj, pV, pinv, pb, pcount, rho, used, first_pool, dirty,
                  admission_own_count, gamma, start, pre_regret, admission_hats,
                  reward_mode, pool_owner, mode, rp, actions, uncert, n_unc, position):
    n, d = b.shape
    eye = np.eye(d)
    regret = 0.
    coefficient, noise_bound, dd, proxy, ridge, norm, scale = rp[0], rp[1], rp[2], rp[3], rp[4], rp[5], rp[6]
    scores, estimate, xx, xy, work = workspace.allocate(X.shape[1], b.shape[1])
    recipients = admitted_owners(admitted, pool_owner)
    for offset in range(len(users)):
        tau, user = start + offset + 1, users[offset]
        was_admitted = admitted[user]
        if was_admitted:
            owner = pool_owner[user]
            np.dot(pool_inv[owner], pool_b[owner], estimate)
            arm = workspace.choose_arm(X[offset], pool_inv[owner], estimate,
                                repo_beta(pool_count[owner], tau, d), scores)
        else:
            if mode == 1 and rho[user] < gamma:
                changed = False
                for j in range(n):
                    if j == user or padj[user, j] or counts[j] == 0:
                        continue
                    slack = gamma - rho[user] - rho[j]
                    if slack <= 0.:
                        continue
                    distance = 0.
                    for c in range(d):
                        diff = hats[user, c] - hats[j, c]
                        distance += diff * diff
                    if distance < slack * slack:
                        padj[user, j] = True
                        padj[j, user] = True
                        if first_pool[user] < 0:
                            first_pool[user] = tau
                        if not admitted[j] and first_pool[j] < 0:
                            first_pool[j] = tau
                        pV[user] += V[j] - eye
                        pb[user] += b[j]
                        pcount[user] += counts[j]
                        changed = True
                        if not admitted[j]:
                            pV[j] += V[user] - eye
                            pb[j] += b[user]
                            pcount[j] += counts[user]
                            dirty[j] = True
                if changed:
                    dirty[user] = True
            if mode == 1 and pcount[user] > counts[user]:
                used[user] += 1
                if dirty[user]:
                    pinv[user] = np.linalg.inv(pV[user])
                    dirty[user] = False
                np.dot(pinv[user], pb[user], estimate)
                arm = workspace.choose_arm(X[offset], pinv[user], estimate, repo_beta(pcount[user], tau, d), scores)
            else:
                arm = workspace.choose_arm(X[offset], inv[user], hats[user], repo_beta(counts[user], tau, d), scores)
        if actions.size:
            actions[offset] = arm
        loss = np.max(means[offset]) - means[offset, arm]
        regret += loss
        if not was_admitted:
            pre_regret[user] += loss
        x = X[offset, arm]
        reward = observe_reward(means[offset, arm], noise[offset], reward_mode)
        workspace.fill_observation(x, reward, xx, xy)
        workspace.update_private_statistics(user, x, xx, xy, V, inv, b, counts, hats, Bcounts, work)
        if mode == 1 and n_unc[0] > 0:
            rho[user] = count_radius(counts[user], coefficient, noise_bound, dd, proxy, ridge, norm, scale)
            # The record joins every provisional pool that contains this agent's records. Only
            # uncertified agents hold provisional pools; they are kept in a compact list, and the
            # whole block is skipped once every agent is certified (nothing reads it then).
            for idx in range(n_unc[0]):
                k = uncert[idx]
                if not (k == user or padj[k, user]) or counts[k] == 0:
                    continue
                for r in range(d):
                    pb[k, r] += xy[r]
                    for c in range(d):
                        pV[k, r, c] += xx[r, c]
                pcount[k] += 1
                dirty[k] = True
        if was_admitted:
            add_observation_to_distinct_pools(
                user, x, xx, xy, adj, pool_owner, shared_V, shared_b, shared_count,
                pool_V, pool_inv, pool_b, pool_count, recipients, work)
        elif counts[user] >= admission_own_count:
            admission_hats[user] = hats[user]
            materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
            ac._admit(user, tau, gamma, V, b, counts, hats, admitted,
                      admission_time, admission_count, adj, shared_V, shared_b,
                      shared_count, pool_V, pool_inv, pool_b, pool_count, 1)
            split_groups_after_admission(user, adj, pool_owner)
            recipients = admitted_owners(admitted, pool_owner)
            if admitted[user] and position[user] >= 0:
                # Swap-remove the newly certified agent from the uncertified list.
                idx = position[user]
                last = uncert[n_unc[0] - 1]
                uncert[idx] = last
                position[last] = idx
                position[user] = -1
                n_unc[0] -= 1
        if (tau & (tau - 1)) == 0:
            refresh_identical_pools(admitted, adj, pool_owner,
                                    pool_V, pool_inv, pool_b, pool_count)
            recipients = admitted_owners(admitted, pool_owner)
    materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
    return regret


class PairwisePolicy(Policy):
    """LC-CLUB-L (an empirical-radius spec of lcclub.policies) with pairwise provisional pools."""

    def __init__(self, spec, source, mode=1):
        if spec.get('method') != 'LC-CLUB-L' or spec.get('pooling_mode', 1) != 1 or 'radius_parameters' not in spec:
            raise ValueError('pairwise pools extend the Full-history empirical LC-CLUB-L policy')
        if mode not in (0, 1):
            raise ValueError('mode must be 0 (LC-CLUB-L) or 1 (pairwise pools)')
        super().__init__(spec, source)
        n, d = source.n, source.d
        self.mode = int(mode)
        p = self.spec['radius_parameters']
        scale = 1. / self.spec['certification_increment']
        if not math.isclose(scale, math.log(source.k)):
            raise ValueError('LC-CLUB-L counts at n / log K')
        self.rp = np.array([p['coefficient'], p['noise_bound'], p['d'], p['lambda_proxy'],
                            p['ridge'], p['norm_bound'], scale], np.float64)
        rho0 = count_radius(0., *self.rp)
        eye = np.repeat(np.eye(d)[None], n, axis=0)
        self.prov = dict(padj=np.zeros((n, n), np.bool_), pV=eye.copy(), pinv=eye.copy(),
                         pb=np.zeros((n, d)), pcount=np.zeros(n, np.int64),
                         rho=np.full(n, rho0), used=np.zeros(n, np.int64),
                         first_pool=np.full(n, -1, np.int64), dirty=np.zeros(n, np.bool_))
        self.spec['method'] = 'LC-CLUB-L-PW' if self.mode else 'LC-CLUB-L'
        self.spec['provisional'] = 'pairwise_full_history' if self.mode else 'none'

    def _uncertified_list(self):
        # Built at the first step from the current state (callers may install a state first).
        if getattr(self, '_uncert', None) is None:
            n = self.source.n
            ids = np.flatnonzero(~self.state['admitted']).astype(np.int64)
            self._uncert = np.zeros(n, np.int64)
            self._uncert[:len(ids)] = ids
            self._position = np.full(n, -1, np.int64)
            self._position[ids] = np.arange(len(ids))
            self._n_unc = np.array([len(ids)], np.int64)
        return self._uncert, self._n_unc, self._position

    def step(self, batch, start, trace=False, regret_trace=None):
        if regret_trace is not None:
            raise ValueError('regret traces are not implemented for the pairwise kernel')
        cfg, st = self.spec, self.state
        actions = np.empty(len(batch[-1]) if trace else 0, np.int64)
        uncert, n_unc, position = self._uncertified_list()
        self.regret += pairwise_loop(*batch, *(st[k] for k in ac.FIELDS), *(self.prov[k] for k in FIELDS),
                                     cfg['admission_own_count'], cfg['gamma'], start, self.pre_regret,
                                     self.admission_hats, self.source.reward_mode, self.pool_owner,
                                     self.mode, self.rp, actions, uncert, n_unc, position)
        return actions

    def audit_provisional(self, atol=1e-6, rtol=None):
        """Each provisional pool equals its agent's records plus its neighbours' full records."""
        rtol = atol if rtol is None else rtol
        st, pv = self.state, self.prov
        eye = np.eye(self.source.d)
        padj = pv['padj']
        assert (padj == padj.T).all() and not padj.diagonal().any()
        for k in np.flatnonzero(~st['admitted']):
            if st['counts'][k] == 0:
                continue
            nb = np.flatnonzero(padj[k])
            V = st['V'][k] + (st['V'][nb] - eye).sum(axis=0)
            np.testing.assert_allclose(pv['pV'][k], V, atol=atol, rtol=rtol)
            np.testing.assert_allclose(pv['pb'][k], st['b'][k] + st['b'][nb].sum(axis=0), atol=atol, rtol=rtol)
            assert pv['pcount'][k] == st['counts'][k] + st['counts'][nb].sum()
            if not pv['dirty'][k]:
                np.testing.assert_allclose(pv['pinv'][k] @ pv['pV'][k], eye, atol=1e-5, rtol=1e-5)

    def metrics(self):
        result = super().metrics()
        if self.mode:
            self.audit_provisional()
        labels = self.source.labels
        i, j = np.triu_indices(len(labels), 1)
        edges = self.prov['padj'][i, j]
        same = labels[i] == labels[j]
        first = self.prov['first_pool']
        result.update(method=self.spec['method'], provisional=self.spec['provisional'],
                      provisional_actions=int(self.prov['used'].sum()),
                      provisional_edge_TP=int(np.sum(edges & same)),
                      provisional_edge_FP=int(np.sum(edges & ~same)),
                      provisional_agents=int(np.sum(first >= 0)),
                      provisional_first=int(first[first >= 0].min()) if (first >= 0).any() else None)
        return result
