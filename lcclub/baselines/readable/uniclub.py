import math

import numpy as np

from .club import CLUB


def theoretical_exploration_rounds(n_users, d, *, gamma, lambda_x, delta=.05, L=1.):
    
    if min(n_users, d, gamma, lambda_x, L) <= 0 or not 0 < delta < 1:
        raise ValueError('invalid UniCLUB calibration')
    log_users = math.log(n_users / delta)
    local_budget = max(8 * L**2 / lambda_x * math.log(n_users * d / delta),
                       512 * d / (gamma**2 * lambda_x) * log_users)
    return math.ceil(16 * n_users * log_users + 4 * n_users * local_budget)


class UniCLUB(CLUB):
    def __init__(self, n_users, d, *, exploration_rounds, lambda_x,
                 delta=.05, L=1., beta=.5, beta_mode=2, quadratic_bonus=False):
        if (not isinstance(exploration_rounds, int) or exploration_rounds < 0
                or not np.isfinite(lambda_x) or lambda_x <= 0
                or not np.isfinite(L) or L <= 0 or not 0 < delta < 1):
            raise ValueError('invalid UniCLUB parameters')
        super().__init__(n_users, d, beta=beta, beta_mode=beta_mode,
                         quadratic_bonus=quadratic_bonus)
        self.exploration_rounds = exploration_rounds
        self.lambda_x, self.delta, self.L = lambda_x, delta, L

    def in_uniform_prefix(self, user):
        return self.counts.sum() < self.exploration_rounds

    def recommend(self, user, contexts, t, random_arm=None):
        if t <= self.exploration_rounds:
            if random_arm is None:
                raise ValueError('UniCLUB exploration requires the paired random arm')
            return int(random_arm)
        return super().recommend(user, contexts, t, random_arm)

    def edge_radius(self, count):
        
        numerator = np.sqrt(2 * np.log(self.n_users / self.delta)
                            + self.d * np.log1p(count * self.L**2 / self.d)) + 1
        return numerator / np.sqrt(1 + count * self.lambda_x / 2)

    def update(self, user, t):
        changed = False
        for neighbour in np.flatnonzero(self.adj[user]):
            if neighbour == user:
                continue
            limit = self.edge_radius(self.counts[user]) + self.edge_radius(self.counts[neighbour])
            if np.linalg.norm(self.hats[user] - self.hats[neighbour]) > limit:
                self.adj[user, neighbour] = self.adj[neighbour, user] = False
                changed = True
        if changed:
            self._rebuild_components()
        return 0, 0
