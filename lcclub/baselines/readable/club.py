import numpy as np

from .common import beta as repository_beta, choose_arm, radius


class CLUB:
    def __init__(self, n_users, d, beta=.5, alpha=1., beta_mode=2,
                 quadratic_bonus=False):
        if n_users < 1 or d < 1 or alpha < 0:
            raise ValueError("invalid CLUB dimensions or alpha")
        self.n_users, self.d = n_users, d
        self.beta, self.alpha = beta, alpha
        self.beta_mode, self.quadratic_bonus = beta_mode, quadratic_bonus
        eye = np.eye(d)
        self.V = np.repeat(eye[None], n_users, axis=0)
        self.inv = self.V.copy()
        self.b = np.zeros((n_users, d))
        self.counts = np.zeros(n_users, dtype=np.int64)
        self.Bcounts = np.zeros(n_users, dtype=np.int64)
        self.hats = np.zeros((n_users, d))
        self.groups = np.zeros(n_users, dtype=np.int64)
        self.gV = self.V.copy()
        self.ginv = self.V.copy()
        self.gb = np.zeros((n_users, d))
        self.gc = np.zeros(n_users, dtype=np.int64)
        self.gs = np.zeros(n_users, dtype=np.int64)
        self.gtheta = np.zeros((n_users, d))
        self.adj = np.ones((n_users, n_users), dtype=bool)
        self.gs[0] = n_users

    def in_uniform_prefix(self, user):
        return False

    def _confidence(self, group, t):
        if self.beta_mode == 2:
            return repository_beta(self.gc[group], t, self.d)
        if self.beta_mode == 1:
            return self.beta * np.sqrt(
                self.d * np.log1p(self.gc[group] / self.d)
                + 4 * np.log(t + 1) + np.log(2)
            ) + 1
        return self.beta

    def recommend(self, user, contexts, t, random_arm=None):
        group = self.groups[user]
        return choose_arm(contexts, self.ginv[group], self.gtheta[group],
                          self._confidence(group, t), self.quadratic_bonus)

    def _rebuild_components(self):
        visited = np.zeros(self.n_users, dtype=bool)
        self.groups[:] = -1
        self.gs[:] = 0
        self.gc[:] = 0
        self.gV[:] = 0.
        self.ginv[:] = 0.
        self.gb[:] = 0.
        self.gtheta[:] = 0.
        eye = np.eye(self.d)
        component = 0
        for root in range(self.n_users):
            if visited[root]:
                continue
            stack = [root]
            visited[root] = True
            members = []
            while stack:
                user = stack.pop()
                members.append(user)
                self.groups[user] = component
                for neighbour in np.flatnonzero(self.adj[user]):
                    if not visited[neighbour]:
                        visited[neighbour] = True
                        stack.append(int(neighbour))
            self.gs[component] = len(members)
            self.gV[component] = eye + sum((self.V[u] - eye for u in members), start=np.zeros_like(eye))
            self.gb[component] = sum((self.b[u] for u in members), start=np.zeros(self.d))
            self.gc[component] = int(self.counts[members].sum())
            self.ginv[component] = np.linalg.inv(self.gV[component])
            self.gtheta[component] = self.ginv[component] @ self.gb[component]
            component += 1
        for group in range(component, self.n_users):
            self.gV[group] = eye
            self.ginv[group] = eye

    def store_info(self, user, x, reward):
        self.V[user] += np.outer(x, x)
        self.b[user] += x * reward
        self.counts[user] += 1
        self.inv[user] = np.linalg.inv(self.V[user])
        self.hats[user] = self.inv[user] @ self.b[user]
        if self.d >= 10 and np.sum(x[6:] ** 2) > .4:
            self.Bcounts[user] += 1
        group = self.groups[user]
        self.gV[group] += np.outer(x, x)
        self.gb[group] += x * reward
        self.gc[group] += 1
        self.ginv[group] = np.linalg.inv(self.gV[group])
        self.gtheta[group] = self.ginv[group] @ self.gb[group]

    def update(self, user, t):
        changed = False
        for neighbour in np.flatnonzero(self.adj[user]):
            neighbour = int(neighbour)
            if neighbour == user or self.counts[neighbour] == 0:
                continue
            limit = self.alpha * (radius(self.counts[user]) + radius(self.counts[neighbour]))
            if np.linalg.norm(self.hats[user] - self.hats[neighbour]) > limit:
                self.adj[user, neighbour] = False
                self.adj[neighbour, user] = False
                changed = True
        if changed:
            self._rebuild_components()
        return 0, 0

    def state_dict(self):
        names = ("V", "inv", "b", "counts", "Bcounts", "hats", "groups", "gV",
                 "ginv", "gb", "gc", "gs", "gtheta", "adj")
        return {name: getattr(self, name).copy() for name in names}
