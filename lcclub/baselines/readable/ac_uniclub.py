import numpy as np

from .common import beta, certificate_radius, choose_arm

PROTOCOL = "direct-neighbor-pooling-stable-ties"


class ACUniCLUB:
    
    def __init__(self, n_users, d, q=500, gamma=.7424621202458749,
                 prefix="uniform", admission="fixed", pooling="full_history", grid=50,
                 R=.5, S=1., delta=.05):
        if n_users < 1 or d < 1:
            raise ValueError("n_users and d must be positive")
        if prefix not in ("uniform", "linucb"):
            raise ValueError("prefix must be uniform or linucb")
        if admission not in ("fixed", "certificate"):
            raise ValueError("admission must be fixed or certificate")
        if pooling not in ("post_certification", "full_history"):
            raise ValueError("pooling must be post_certification or full_history")
        if (admission == "fixed" and q < 1) or q < 0:
            raise ValueError("fixed admission requires q >= 1")
        if grid < 1 or gamma <= 0 or not 0 < delta < 1:
            raise ValueError("invalid certificate settings")
        self.n_users, self.d = n_users, d
        self.q, self.gamma = q, gamma
        self.prefix, self.admission, self.pooling = prefix, admission, pooling
        self.grid, self.R, self.S, self.delta = grid, R, S, delta

        
        self.V = np.array([np.eye(d) for _ in range(n_users)])
        self.inv = self.V.copy()
        self.b = np.zeros((n_users, d))
        self.counts = np.zeros(n_users, dtype=np.int64)
        self.hats = np.zeros((n_users, d))  
        self.Bcounts = np.zeros(n_users, dtype=np.int64)  

        self.admitted = np.zeros(n_users, dtype=bool)  
        self.admission_time = np.full(n_users, -1, dtype=np.int64)
        self.admission_count = np.zeros(n_users, dtype=np.int64)
        self.adj = np.zeros((n_users, n_users), dtype=bool)

        
        self.shared_V = np.zeros((n_users, d, d))
        self.shared_b = np.zeros((n_users, d))
        self.shared_count = np.zeros(n_users, dtype=np.int64)

    def in_uniform_prefix(self, user):
        return (not self.admitted[user]
                and self.prefix == "uniform" and self.counts[user] < self.q)

    def get_pool(self, user):
        
        V = np.eye(self.d)
        b = np.zeros(self.d)
        count = 0
        for other in range(self.n_users):
            if other == user or self.adj[user, other]:
                V += self.shared_V[other]
                b += self.shared_b[other]
                count += self.shared_count[other]
        return V, b, count

    def recommend(self, user, contexts, t, random_arm=None):
        
        
        if self.in_uniform_prefix(user):
            if random_arm is None or not 0 <= random_arm < len(contexts):
                raise ValueError("uniform prefix requires a sampled random_arm")
            return int(random_arm)
        if self.admitted[user]:
            
            V, b, count = self.get_pool(user)
            inverse = np.linalg.inv(V)
            theta = inverse @ b
        else:
            
            inverse = self.inv[user]
            theta = self.hats[user]
            count = self.counts[user]
        return choose_arm(contexts, inverse, theta, beta(count, t, self.d))

    def store_info(self, user, x, reward):
        
        self.V[user] += np.outer(x, x)
        self.b[user] += x * reward
        self.counts[user] += 1
        self.inv[user] = np.linalg.inv(self.V[user])
        self.hats[user] = self.inv[user] @ self.b[user]
        if self.d >= 10 and np.sum(x[6:10] ** 2) > .4:
            self.Bcounts[user] += 1

        if self.admitted[user]:
            
            self.shared_V[user] += np.outer(x, x)
            self.shared_b[user] += x * reward
            self.shared_count[user] += 1

    def update(self, user, t):
        
        if self.admitted[user]:
            return False
        if self.admission == "fixed":
            
            ready = self.counts[user] >= self.q
        else:
            
            on_grid = self.counts[user] % self.grid == 0
            error_bound = certificate_radius(
                self.V[user], self.n_users, self.R, self.S, self.delta
            ) if on_grid else np.inf
            ready = error_bound < self.gamma / 4
        if ready:
            self.admit(user, t)
        return bool(ready)

    def admit(self, user, t):
        
        if self.admitted[user]:
            return
        self.admission_time[user] = t
        self.admission_count[user] = self.counts[user]
        
        if self.pooling == "full_history":
            self.shared_V[user] = self.V[user] - np.eye(self.d)
            self.shared_b[user] = self.b[user].copy()
            self.shared_count[user] = self.counts[user]

        for other in range(self.n_users):
            if other == user or not self.admitted[other]:
                continue
            difference = self.hats[user] - self.hats[other]
            
            
            if difference @ difference <= self.gamma ** 2 / 4:
                self.adj[user, other] = True
                self.adj[other, user] = True
        self.admitted[user] = True

    def state_dict(self):
        
        names = ("V", "inv", "b", "counts", "Bcounts", "hats", "admitted",
                 "admission_time", "admission_count", "adj", "shared_V", "shared_b", "shared_count")
        state = {name: getattr(self, name).copy() for name in names}
        pools = [self.get_pool(user) for user in range(self.n_users)]
        state["pool_V"] = np.array([pool[0] for pool in pools])
        state["pool_inv"] = np.array([np.linalg.inv(pool[0]) for pool in pools])
        state["pool_b"] = np.array([pool[1] for pool in pools])
        state["pool_count"] = np.array([pool[2] for pool in pools], dtype=np.int64)
        return state
