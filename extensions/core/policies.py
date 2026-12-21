"""Policies used by the extensions beyond those of lcclub.policies.

NativePolicy      CLUB and SCLUB of lcclub with their coefficients given explicitly (the release
                  policies fix CLUB at 1 and SCLUB at (1, sqrt 2)); used by the compass search.
ReleasedUniCLUB   UniCLUB with the rule of its released code, with separate factors on its
                  deletion and exploration coefficients; used by the compass search.
TheoremPersonal   the configuration of Theorem 3 (LC-CLUB-L) on the Gaussian-perturbed setting,
                  where the theorem's certification count exceeds the horizon, so the policy is
                  personal LinUCB with the prescribed ridge and confidence coefficient.
"""
import math

import numpy as np
from numba import njit

from lcclub import sclub_fast
from lcclub.baselines.kernels import club_experiment as club
from lcclub.baselines.kernels.binary_protocol import observe_reward, repo_beta
from lcclub.baselines.kernels.sclub_experiment import rank1, ucb_scores
from lcclub.policies import Policy, edge_metrics


class NativePolicy(Policy):
    """Release CLUB (coefficient alpha, optional test of unseen neighbours) or SCLUB (alpha, alpha_p)."""

    def __init__(self, spec, source):
        super().__init__(spec, source)
        if spec["kind"] == "ref":
            self.sclub_cache = sclub_fast.build_cache(self.state, spec["alpha"])

    def step(self, batch, start, trace=False, regret_trace=None):
        spec = self.spec
        common = dict(start=start, alpha=spec["alpha"], beta_mode=2, reward_mode=self.source.reward_mode)
        if spec["kind"] == "club":
            result = club.run_kernel(*batch, self.state, test_unseen=spec["test_unseen"], **common)
        else:
            result = sclub_fast.run_kernel(*batch, self.state, alpha_p=spec["alpha_p"],
                                           cache=self.sclub_cache, **common)
        self.regret += float(result["regret"])
        return np.empty(0, np.int64)


# --- UniCLUB, rule of its released code ---------------------------------------------------------
#
# exploration  arms are uniform until every user has at least one observation and
#              a_u r(T_i) <= dist / 4 for every user i, with r(T) = sqrt((1 + ln(1 + T)) / (1 + T)),
#              a_u = 1.4 and dist = 5 (released values; the test is made after each round);
# deletion     the edge (i, j) is deleted once both users have observations and
#              || theta_i / ||theta_i|| - theta_j / ||theta_j|| || > a_c (r(T_i) + r(T_j)), a_c = 1.75;
# action       after the switch, LinUCB on the statistics of the user's connected component.
# Edge deletion runs in every round, also during exploration. Ridge 1 and the UCB coefficient are
# those of the other methods here. The factors multiply a_c (deletion) and a_u (exploration).

EXPLORE, DELETE, DIST = 1.4, 1.75, 5.


def switch_count(coefficient, dist=DIST):
    """Smallest count n >= 1 with coefficient * r(n) <= dist / 4."""
    n = 1
    while coefficient * np.sqrt((1. + np.log1p(n)) / (1. + n)) > dist / 4.:
        n += 1
    return n


@njit(cache=True)
def _prune_normalized(user, alpha, adj, hats, counts):
    n, d = hats.shape
    own = np.sqrt(np.sum(hats[user] ** 2))
    if own == 0.:
        return False
    changed = False
    for other in range(n):
        if other == user or not adj[user, other] or counts[other] == 0:
            continue
        norm = np.sqrt(np.sum(hats[other] ** 2))
        if norm == 0.:
            continue
        distance = 0.
        for c in range(d):
            diff = hats[user, c] / own - hats[other, c] / norm
            distance += diff * diff
        limit = alpha * (club._radius(counts[user]) + club._radius(counts[other]))
        if distance > limit * limit:
            adj[user, other] = False
            adj[other, user] = False
            changed = True
    return changed


@njit(cache=True, nogil=True)
def _uniclub_kernel(X, means, noise, choices, users, V, inv, b, counts, Bcounts, hats, groups,
                    gV, ginv, gb, gc, gs, gtheta, adj, flags, alpha, need, start, reward_mode):
    # flags[0]: 1 once exploration has ended; flags[1]: users still below the count `need`;
    # flags[2]: round of the switch; flags[3]: uniform rounds.
    regret = 0.
    prefix_regret = 0.
    d = b.shape[1]
    for offset in range(len(users)):
        tau, user = start + offset + 1, users[offset]
        group = groups[user]
        explore = flags[0] == 0
        if explore:
            arm = int(choices[offset])
            flags[3] += 1
        else:
            arm = club._choose_arm(X[offset], ginv[group], gtheta[group], repo_beta(gc[group], tau, d), 0)
        loss = np.max(means[offset]) - means[offset, arm]
        regret += loss
        if explore:
            prefix_regret += loss
        reward = observe_reward(means[offset, arm], noise[offset], reward_mode)
        x = X[offset, arm]
        V[user] += np.outer(x, x)
        b[user] += x * reward
        counts[user] += 1
        club._rank1(inv[user], x)
        hats[user] = inv[user] @ b[user]
        if x.shape[0] >= 10 and np.sum(x[6:] ** 2) > .4:
            Bcounts[user] += 1
        gV[group] += np.outer(x, x)
        gb[group] += x * reward
        gc[group] += 1
        club._rank1(ginv[group], x)
        gtheta[group] = ginv[group] @ gb[group]
        if _prune_normalized(user, alpha, adj, hats, counts):
            club._rebuild_components_fast(adj, V, b, counts, groups, gV, ginv, gb, gc, gs, gtheta)
        if explore and counts[user] == need:
            flags[1] -= 1
            if flags[1] == 0:
                flags[0] = 1
                flags[2] = tau
    return regret, prefix_regret


class ReleasedUniCLUB:
    def __init__(self, source, deletion_factor=1., exploration_factor=1.):
        n, d = source.n, source.d
        self.source = source
        self.state = club.new_state(n, d)
        self.state['gs'][0] = n
        self.alpha = DELETE * deletion_factor
        self.need = switch_count(EXPLORE * exploration_factor)
        self.flags = np.array([0, n, -1, 0], np.int64)
        self.spec = dict(method='UniCLUB-R', kind='unirel', q=0, deletion_factor=deletion_factor,
                         exploration_factor=exploration_factor, deletion_coefficient=self.alpha,
                         exploration_coefficient=EXPLORE * exploration_factor, dist=DIST,
                         switch_own_count=self.need)
        self.regret, self.uniform_regret = 0., 0.

    def step(self, batch, start, trace=False, regret_trace=None):
        regret, prefix = _uniclub_kernel(*batch, *(self.state[k] for k in club.FIELDS), self.flags, self.alpha,
                                         self.need, start, self.source.reward_mode)
        self.regret += float(regret)
        self.uniform_regret += float(prefix)
        return np.empty(0, np.int64)

    def metrics(self):
        st = self.state
        try:
            club.audit(st)
            tolerance = None
        except AssertionError:
            tolerance = 1e-6            # rank-one drift over long runs
            club.audit(st, atol=tolerance)
        groups = st['groups']
        switched = bool(self.flags[0])
        assert switched == (st['counts'].min() >= self.need)
        return dict(method='UniCLUB-R', regret=self.regret, uniform_actions=int(self.flags[3]),
                    calendar_prefix_regret=self.uniform_regret, switched=switched,
                    switch_round=int(self.flags[2]) if switched else None, switch_own_count=self.need,
                    n_clusters=int(len(np.unique(groups))), audit_tolerance=tolerance,
                    edge_semantics='effective_pool_pairs', raw_graph=edge_metrics(st['adj'], self.source.labels),
                    **edge_metrics(groups[:, None] == groups[None, :], self.source.labels))


# --- Theorem 3 on the Gaussian-perturbed setting ------------------------------------------------

@njit(cache=True)
def _theorem_batch(menus, means, noise, users, inverse, response, counts, ridge, R, S, A):
    regret = 0.
    d = response.shape[1]
    for offset, user in enumerate(users):
        beta = R * np.sqrt(d * np.log1p(counts[user] / d) + A) + np.sqrt(ridge) * S
        estimate = inverse[user] @ response[user]
        arm = np.argmax(ucb_scores(menus[offset], inverse[user], estimate, beta))
        x = menus[offset, arm]
        y = means[offset, arm] + noise[offset]
        response[user] += y * x
        rank1(inverse[user], x)
        counts[user] += 1
        regret += np.max(means[offset]) - means[offset, arm]
    return regret


class TheoremPersonal:
    """LC-CLUB-L with the constants of Theorem 3 (delta = T^-2) where its count n_L exceeds T.

    The policy computes n_L and its burn-in term from the theorem and refuses to run unless both
    exceed the horizon; it then never certifies and is personal LinUCB with the theorem's ridge
    and confidence coefficient."""

    def __init__(self, cfg, source):
        T, v, d, K = cfg["rounds"], cfg["context_variance"], source.d, source.k
        if source.arm_space != "perturbed_h2a4" or source.reward_mode:
            raise ValueError("the theorem configuration requires Gaussian contexts and rewards")
        delta, self.R, self.S = T ** -2, cfg["reward_sd"], cfg["certification"]["norm_bound"]
        M, gamma = cfg["center_norm"], source.gamma
        alpha = 1 / (256 * math.log(2 * math.e * K))
        self.ridge = (M + math.sqrt(v * (2 * d * math.log(2) + 4 * math.log(3 * K * T / delta)))) ** 2
        self.A = 2 * math.log(3 * source.n / delta)
        D = (128 * self.R ** 2 / gamma ** 2
             * (self.A + d * math.log1p(512 * self.R ** 2 / (gamma ** 2 * alpha * v)))
             + 8 * self.ridge * self.S / gamma)
        n_precision = math.ceil(4 * D / (alpha * v))
        B2 = M ** 2 / v
        r_bound = max(1., 8 * math.log(4 * K * 2 ** (d / 2) * (B2 + 8) / alpha))
        burn_upper = math.ceil(16 * (2 * B2 + 2 * r_bound) * math.log(3 * d * source.n / delta) / alpha)
        if not burn_upper < n_precision or not T < n_precision:
            raise ValueError("the theorem's count does not exceed the horizon; this policy assumes it does")
        self.spec = dict(method="theorem", kind="theorem", admission_own_count=n_precision,
                         burn_in_upper=burn_upper, ridge=self.ridge, delta=delta, alpha_K=alpha,
                         noise_bound=self.R, parameter_norm_bound=self.S, gap_lower_bound=gamma)
        self.inverse = np.repeat((np.eye(d) / self.ridge)[None, :, :], source.n, axis=0)
        self.response = np.zeros((source.n, d))
        self.counts = np.zeros(source.n, dtype=np.int64)
        self.regret = 0.

    def step(self, batch, start, trace=False, regret_trace=None):
        menus, means, noise, _, users = batch
        self.regret += float(_theorem_batch(menus, means, noise, users, self.inverse, self.response,
                                            self.counts, self.ridge, self.R, self.S, self.A))
        return np.empty(0, np.int64)

    def metrics(self):
        assert self.counts.max() < self.spec["admission_own_count"]
        assert np.all(np.isfinite(self.inverse)) and np.all(np.isfinite(self.response))
        return dict(method="theorem", regret=self.regret, admitted=0, edge_TP=0, edge_FP=0,
                    first_admission=None, last_admission=None,
                    admission_own_count=self.spec["admission_own_count"])
