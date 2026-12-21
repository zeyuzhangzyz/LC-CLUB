import numpy as np

from .common import beta as repository_beta, choose_arm, radius


class SCLUB:
    
    def __init__(self, n_users, d, variant="live", groups=None, q=0,
                 beta=.5, alpha=1., alpha_p=np.sqrt(2.), beta_mode=2,
                 quadratic_bonus=False):
        if variant not in ("paper", "live", "independent", "oracle"):
            raise ValueError("unknown SCLUB variant")
        if n_users < 1 or d < 1 or q < 0:
            raise ValueError("invalid sizes or quota")
        self.n_users, self.d, self.variant = n_users, d, variant
        self.q, self.beta = q, beta
        self.alpha, self.alpha_p = alpha, alpha_p
        self.beta_mode, self.quadratic_bonus = beta_mode, quadratic_bonus
        if groups is None:
            if variant == "oracle":
                raise ValueError("oracle requires explicit truth labels as groups")
            groups = np.arange(n_users) if variant == "independent" else np.zeros(n_users)
        self.groups = np.asarray(groups, dtype=np.int64).copy()
        if self.groups.shape != (n_users,) or np.any(self.groups < 0) or np.any(self.groups >= n_users):
            raise ValueError("groups must have one id in [0, n_users) per user")

        self.V = np.array([np.eye(d) for _ in range(n_users)])
        self.inv = self.V.copy()
        self.b = np.zeros((n_users, d))
        self.counts = np.zeros(n_users, dtype=np.int64)
        self.hats = np.zeros((n_users, d))
        self.Bcounts = np.zeros(n_users, dtype=np.int64)

        
        self.gV = self.V.copy()
        self.ginv = self.V.copy()
        self.gb = np.zeros((n_users, d))
        self.gc = np.zeros(n_users, dtype=np.int64)
        self.gs = np.bincount(self.groups, minlength=n_users)
        self.gtheta = np.zeros((n_users, d))
        self.checked = np.zeros(n_users, dtype=bool)
        self.pivot = np.zeros((n_users, d))
        self.pc = np.zeros(n_users, dtype=np.int64)

    def reset_phase(self, t):
        
        
        phase_time = t + 1 if self.variant == "paper" else t
        
        
        if self.variant in ("paper", "live") and phase_time & (phase_time - 1) == 0:
            self.checked[:] = False
            for group in range(self.n_users):
                if self.gs[group] > 0:
                    self.pivot[group] = self.gtheta[group].copy()
                    self.pc[group] = self.gc[group]

    def confidence(self, group, t):
        if self.beta_mode == 2:
            return repository_beta(self.gc[group], t, self.d)
        if self.beta_mode == 1:
            return self.beta * np.sqrt(
                self.d * np.log1p(self.gc[group] / self.d)
                + 4 * np.log(t + 1) + np.log(2)
            ) + 1
        return self.beta

    def in_uniform_prefix(self, user):
        return self.counts[user] < self.q

    def recommend(self, user, contexts, t, random_arm=None):
        
        self.reset_phase(t)
        if self.in_uniform_prefix(user):
            if random_arm is None or not 0 <= random_arm < len(contexts):
                raise ValueError("uniform prefix requires a sampled random_arm")
            return int(random_arm)
        group = self.groups[user]
        return choose_arm(contexts, self.ginv[group], self.gtheta[group],
                          self.confidence(group, t), self.quadratic_bonus)

    def rebuild_group(self, group):
        
        members = np.flatnonzero(self.groups == group)
        self.gV[group] = np.eye(self.d)
        self.gb[group] = np.zeros(self.d)
        self.gc[group] = 0
        self.gs[group] = len(members)
        for user in members:
            self.gV[group] += self.V[user] - np.eye(self.d)
            self.gb[group] += self.b[user]
            self.gc[group] += self.counts[user]
        self.ginv[group] = np.linalg.inv(self.gV[group])
        self.gtheta[group] = self.ginv[group] @ self.gb[group]

    def store_info(self, user, x, reward):
        
        self.V[user] += np.outer(x, x)
        self.b[user] += x * reward
        self.counts[user] += 1
        self.inv[user] = np.linalg.inv(self.V[user])
        self.hats[user] = self.inv[user] @ self.b[user]
        if self.d >= 10 and np.sum(x[6:] ** 2) > .4:
            self.Bcounts[user] += 1
        self.rebuild_group(self.groups[user])

    def split(self, user):
        
        old_group = self.groups[user]
        if self.gs[old_group] <= 1:
            return int(old_group)
        new_group = int(np.flatnonzero(self.gs == 0)[0])
        
        self.groups[user] = new_group
        self.rebuild_group(old_group)
        self.rebuild_group(new_group)
        self.pivot[new_group] = self.hats[user].copy()
        self.pc[new_group] = self.counts[user]
        return new_group

    def merge(self, left, right):
        
        if left == right or self.gs[left] == 0 or self.gs[right] == 0:
            return
        self.groups[self.groups == right] = left
        self.rebuild_group(left)
        self.rebuild_group(right)
        

    def should_split(self, user, t):
        
        group = self.groups[user]
        if self.gs[group] <= 1:
            return False
        if self.variant == "paper":
            difference = self.hats[user] - self.pivot[group]
            limit = self.alpha * (radius(self.counts[user]) + radius(self.pc[group]))
            frequency_violation = any(
                abs(self.counts[other] - self.counts[user]) / t > 2 * self.alpha_p * radius(t)
                for other in np.flatnonzero(self.groups == group)
            )
        else:
            difference = self.hats[user] - self.gtheta[group]
            limit = self.alpha * (radius(self.counts[user]) + radius(self.gc[group]))
            frequency_violation = abs(
                
                
                self.counts[user] / t - self.gc[group] / (self.gs[group] * t)
            ) > self.alpha_p * radius(t)
        return bool(difference @ difference > limit ** 2 or frequency_violation)

    def merge_checked_groups(self, t):
        
        eligible = []
        for group in range(self.n_users):
            members = self.groups == group
            if self.gs[group] > 0 and np.all(self.checked[members]):
                eligible.append(group)

        frequency_limit = self.alpha_p * radius(t)
        if self.variant == "live":
            frequency_limit *= .5
        merges = 0
        
        for index, left in enumerate(eligible):
            if self.gs[left] == 0:
                continue
            for right in eligible[index + 1:]:
                if self.gs[right] == 0:
                    continue
                left_frequency = self.gc[left] / (self.gs[left] * t)
                right_frequency = self.gc[right] / (self.gs[right] * t)
                if abs(left_frequency - right_frequency) >= frequency_limit:
                    continue
                limit = .5 * self.alpha * (radius(self.gc[left]) + radius(self.gc[right]))
                difference = self.gtheta[left] - self.gtheta[right]
                if difference @ difference < limit ** 2:
                    self.merge(left, right)
                    merges += 1
        return merges

    def update(self, user, t):
        
        if self.variant in ("independent", "oracle"):
            return 0, 0
        self.checked[user] = True
        splits = 0
        if self.should_split(user, t):
            self.split(user)
            splits = 1
        return splits, self.merge_checked_groups(t)

    def state_dict(self):
        names = ("V", "inv", "b", "counts", "Bcounts", "hats", "groups", "gV",
                 "ginv", "gb", "gc", "gs", "gtheta", "checked", "pivot", "pc")
        return {name: getattr(self, name).copy() for name in names}


class UniCLUB(SCLUB):
    
    def __init__(self, n_users, d, threshold, **kwargs):
        if threshold < 1:
            raise ValueError("threshold must be positive")
        
        kwargs.setdefault("beta_mode", 2)
        super().__init__(n_users, d, variant="live", **kwargs)
        self.threshold = threshold
        self.switch_time = -1

    def in_uniform_prefix(self, user):
        return self.switch_time < 0

    def update(self, user, t):
        result = super().update(user, t)
        if self.switch_time < 0 and np.all(self.counts >= self.threshold):
            self.switch_time = t
        return result
