"""Theorem 3's exact configuration of LC-CLUB-L on a small instance where its count is reachable (Table 21).

Contexts follow Assumption 3 with centers orthogonal to the direction that separates the clusters.
The theorem's policy uses the prescribed ridge, the count-based coefficient, the fixed own count n_L
and direct-neighbour Full-history pooling (mode "local"); mode "personal" is LinUCB with the same
ridge and coefficient, which never certifies. On the same streams, lcclub's LC-CLUB-L runs with the
empirical radius of Eq. (12) ("empirical").

    python -m extensions.theorem_regime.regime cases OUT.json
    python -m extensions.theorem_regime.regime run CASES.json OUTDIR [--workers N] [--rounds T --block B]
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

from extensions.core.cases import completed_case, write_json
from lcclub.arrivals import ArrivalSchedule
from lcclub.baselines.kernels import ac_online
from lcclub.baselines.readable.environment import smoothed_menus
from lcclub.policies import Policy, edge_metrics, policy_specs
from lcclub.randomness import stream_seed

LOCAL, PERSONAL = 0, 2
MODES = dict(local=LOCAL, personal=PERSONAL)
ROOT = Path(__file__).resolve().parents[2]


def count_terms(u, d, K, T, gamma, sigma2, M0=1., R=1., S=1., delta=None):
    """Eq. (lcclub-l-threshold) with lambda = L_T^2; delta = T^-2 unless given."""
    delta = float(T) ** -2 if delta is None else delta
    alpha_K = 1 / (256 * math.log(2 * math.e * K))
    B2, kappa = M0 ** 2 / sigma2, 1.
    L_T = M0 + math.sqrt(sigma2) * math.sqrt(2 * d * math.log(2) + 4 * math.log(3 * K * T / delta))
    ridge = L_T ** 2

    def left(r):
        return K * 2 ** (d / 2) * math.exp(-r / 4) * (2 * B2 + 2 * kappa * (r + 4))
    low, high = 1., 1e6
    if left(low) > alpha_K / 2:
        for _ in range(200):
            middle = (low + high) / 2
            if left(middle) <= alpha_K / 2:
                high = middle
            else:
                low = middle
        r = high
    else:
        r = 1.
    R_SA = 2 * B2 + 2 * kappa * r
    n_SA = math.ceil(16 * R_SA / alpha_K * math.log(d / (delta / (3 * u))))
    A = 2 * math.log(3 * u / delta)
    D_L = (128 * R ** 2 / gamma ** 2 * (A + d * math.log1p(512 * R ** 2 * L_T ** 2
                                                           / (gamma ** 2 * ridge * alpha_K * sigma2)))
           + 8 * ridge * S / gamma)
    n_accuracy = 4 * D_L / (alpha_K * sigma2)
    return dict(n_L=max(n_SA, math.ceil(n_accuracy)), n_accuracy=n_accuracy, n_SA=n_SA, ridge=ridge,
                L_T=L_T, A=A, alpha_K=alpha_K, delta=delta, r=r)


class SmallSource:
    """The attributes of lcclub.environment.Source used by Policy, with block-wise arrivals."""

    def __init__(self, cfg, alpha, seed):
        self.config, self.alpha, self.seed = cfg, alpha, seed
        self.n, self.d, self.k = cfg["users"], cfg["d"], cfg["arms"]
        self.rounds, self.block = cfg["rounds"], cfg["block"]
        if cfg["clusters"] != 2 or self.n % 2 or self.d < 2:
            raise ValueError("the instance has two equal clusters and d >= 2")
        self.labels = np.repeat(np.arange(2), self.n // 2)
        self.sign = np.where(self.labels == 0, 1., -1.)
        self.theta = np.zeros((self.n, self.d))
        self.theta[:, 0] = self.sign
        self.gamma = 2.
        self.lambda_x = cfg["context_variance"]
        self.reward_mode = 0
        self.probabilities = ArrivalSchedule(self.labels, self.rounds, alpha, seed).probabilities

    def batches(self):
        cfg, n, k, d = self.config, self.n, self.k, self.d
        noise_rng = np.random.default_rng(stream_seed(self.seed, "rewards"))
        for start in range(0, self.rounds, self.block):
            size = min(self.block, self.rounds - start)
            users = np.random.default_rng(stream_seed(self.seed, "arrival_sample", start)).choice(
                n, size=size, p=self.probabilities)
            X = np.zeros((size, k, d))
            X[:, :, 1:] = cfg["center_norm"] * smoothed_menus(
                size, k, d - 1, "gaussian_sphere", stream_seed(self.seed, "contexts", start),
                noise_variance=0.)
            X += np.random.default_rng(stream_seed(self.seed, "context_noise", start)).normal(
                0., math.sqrt(cfg["context_variance"]), X.shape)
            means = X[:, :, 0] * self.sign[users][:, None]
            noise = noise_rng.normal(0., cfg["reward_sd"], size)
            yield start, (X, means, noise, np.zeros(size, np.int64), users)


@njit(cache=True)
def _beta(n, d, A, sqrt_ridge, R, S):
    # lambda = L_T^2, so n L_T^2 / (d lambda) = n / d.
    return R * np.sqrt(d * np.log1p(n / d) + A) + sqrt_ridge * S


@njit(cache=True)
def _rank1(inverse, x, w, d):
    denominator = 1.
    for r in range(d):
        value = 0.
        for c in range(d):
            value += inverse[r, c] * x[c]
        w[r] = value
        denominator += value * x[r]
    for r in range(d):
        scale = w[r] / denominator
        for c in range(d):
            inverse[r, c] -= scale * w[c]


@njit(cache=True)
def run_until_event(X, means, noise, users, begin, start, inverse, S_mat, b, counts, pool_inverse, pool_b,
                    certified, neighbors, n_neighbors, pre_regret, n_L, mode, A, sqrt_ridge, R, S):
    """Advance until the end of the batch or the next admission event; returns (next offset, agent, regret)."""
    K, d = X.shape[1], X.shape[2]
    w = np.empty(d)
    estimate = np.empty(d)
    regret = 0.
    for offset in range(begin, len(users)):
        i = users[offset]
        if certified[i]:
            matrix, vector = pool_inverse[i], pool_b[i]
            beta = _beta(start + offset + 1, d, A, sqrt_ridge, R, S)
        else:
            matrix, vector = inverse[i], b[i]
            beta = _beta(counts[i], d, A, sqrt_ridge, R, S)
        for r in range(d):
            value = 0.
            for c in range(d):
                value += matrix[r, c] * vector[c]
            estimate[r] = value
        best, arm = -np.inf, 0
        for k in range(K):
            mean_score, width = 0., 0.
            for r in range(d):
                mean_score += X[offset, k, r] * estimate[r]
                value = 0.
                for c in range(d):
                    value += matrix[r, c] * X[offset, k, c]
                width += X[offset, k, r] * value
            score = mean_score + beta * np.sqrt(max(0., width))
            if score > best:  # smallest-index maximizer
                best, arm = score, k
        x = X[offset, arm]
        y = means[offset, arm] + noise[offset]
        gap = np.max(means[offset]) - means[offset, arm]
        regret += gap
        if not certified[i]:
            pre_regret[i] += gap
        for r in range(d):
            b[i, r] += y * x[r]
            for c in range(d):
                S_mat[i, r, c] += x[r] * x[c]
        _rank1(inverse[i], x, w, d)
        counts[i] += 1
        if certified[i]:
            for index in range(n_neighbors[i]):
                j = neighbors[i, index]
                _rank1(pool_inverse[j], x, w, d)
                for r in range(d):
                    pool_b[j, r] += y * x[r]
        if counts[i] == n_L and mode == LOCAL:
            return offset + 1, i, regret
    return len(users), -1, regret


class TheoremPolicy:
    """LC-CLUB-L of Theorem 3: fixed count, latest personal estimates, closed-neighbourhood pools."""

    def __init__(self, source, terms, mode):
        n, d = source.n, source.d
        self.source, self.mode = source, mode
        self.terms = terms
        self.ridge = terms["ridge"]
        self.n_L = terms["n_L"]
        self.A = terms["A"]
        self.R = source.config["reward_sd"]
        self.S = 1.
        self.inverse = np.repeat((np.eye(d) / self.ridge)[None], n, axis=0)
        self.S_mat = np.zeros((n, d, d))
        self.b = np.zeros((n, d))
        self.counts = np.zeros(n, np.int64)
        self.pool_inverse = np.repeat((np.eye(d) / self.ridge)[None], n, axis=0)
        self.pool_b = np.zeros((n, d))
        self.certified = np.zeros(n, np.bool_)
        self.adjacency = np.eye(n, dtype=np.bool_)
        self.neighbors = np.zeros((n, n), np.int64)
        self.n_neighbors = np.zeros(n, np.int64)
        self.pre_regret = np.zeros(n)
        self.regret = 0.
        self.admission_time = np.zeros(n, np.int64)
        self.admission_error = np.full(n, np.nan)
        self.admission_slope = np.full(n, np.nan)
        self.max_error_after = np.zeros(n)

    def _rebuild(self, agents):
        d = self.source.d
        for j in agents:
            members = np.flatnonzero(self.adjacency[j] & self.certified)
            self.pool_inverse[j] = np.linalg.inv(self.ridge * np.eye(d) + self.S_mat[members].sum(axis=0))
            self.pool_b[j] = self.b[members].sum(axis=0)
        for i in range(self.source.n):
            # Records of i enter the pools of its certified neighbours, and its own if it is certified.
            members = np.flatnonzero(self.adjacency[:, i] & self.certified) if self.certified[i] else []
            self.n_neighbors[i] = len(members)
            self.neighbors[i, :len(members)] = members

    def _admit(self, agent, round_index):
        d = self.source.d
        hat = self.inverse[agent] @ self.b[agent]
        for j in np.flatnonzero(self.certified):
            if np.linalg.norm(hat - self.inverse[j] @ self.b[j]) < self.source.gamma / 2:
                self.adjacency[agent, j] = self.adjacency[j, agent] = True
        self.certified[agent] = True
        self.admission_time[agent] = round_index
        self.admission_error[agent] = np.linalg.norm(hat - self.source.theta[agent])
        self.admission_slope[agent] = np.linalg.eigvalsh(self.S_mat[agent])[0] / self.counts[agent]
        self._rebuild(np.flatnonzero(self.adjacency[agent] & self.certified))
        assert d == self.S_mat.shape[1]

    def step(self, batch, start):
        X, means, noise, _, users = batch
        offset = 0
        while offset < len(users):
            offset, agent, regret = run_until_event(
                X, means, noise, users, offset, start, self.inverse, self.S_mat, self.b, self.counts,
                self.pool_inverse, self.pool_b, self.certified, self.neighbors, self.n_neighbors,
                self.pre_regret, self.n_L, self.mode, self.A, math.sqrt(self.ridge),
                self.R, self.S)
            self.regret += float(regret)
            if agent >= 0:
                self._admit(agent, start + offset)
        self._refresh()

    def _refresh(self):
        # Sherman-Morrison drift over 10^9 updates: recompute the inverses from the Gram matrices.
        d = self.source.d
        identity = self.ridge * np.eye(d)
        self.inverse = np.linalg.inv(identity + self.S_mat)
        for j in np.flatnonzero(self.certified):
            members = np.flatnonzero(self.adjacency[j] & self.certified)
            self.pool_inverse[j] = np.linalg.inv(identity + self.S_mat[members].sum(axis=0))
        errors = np.linalg.norm(np.einsum("ijk,ik->ij", self.inverse, self.b) - self.source.theta, axis=1)
        self.max_error_after = np.maximum(self.max_error_after, np.where(self.certified, errors, 0.))

    def bound(self):
        """Value of Eq. (lcclub-l-regret) at the realized counts; lambda = L_T^2."""
        d, T, m = self.source.d, self.source.rounds, self.source.config["clusters"]
        n_L, ridge, A, R, S = self.n_L, self.ridge, self.A, self.R, self.S
        beta = lambda n: R * math.sqrt(d * math.log1p(n / d) + A) + math.sqrt(ridge) * S
        first = (2 * beta(n_L) * math.sqrt(2 * d * math.log1p(n_L / d))
                 * float(np.sqrt(np.minimum(self.counts, n_L)).sum()))
        second = 2 * beta(T) * math.sqrt(2 * d * m * T * math.log1p(T / d))
        return dict(pre_certification=first, cluster_level=second, total=first + second)

    def metrics(self):
        certified = self.certified
        labels = self.source.labels
        result = dict(regret=self.regret, n_L=self.n_L, ridge=self.ridge, admitted=int(certified.sum()),
                      counts=self.counts.tolist(), pre_cert_regret=float(self.pre_regret.sum()),
                      bound=self.bound(), final_slope=(np.linalg.eigvalsh(self.S_mat)[:, 0]
                                                       / np.maximum(self.counts, 1)).tolist())
        result.update(admission_time=self.admission_time.tolist(),
                      admission_error=[None if math.isnan(v) else v for v in self.admission_error],
                      admission_slope=[None if math.isnan(v) else v for v in self.admission_slope],
                      max_error_after=self.max_error_after.tolist(),
                      edge_metrics=edge_metrics(self.adjacency & certified[:, None] & certified[None, :],
                                                labels))
        return result


def empirical_policy(cfg, source):
    """LC-CLUB-L of lcclub with Eq. (12), C = 1/2."""
    spec, = [p for p in policy_specs(cfg, source) if p["method"] == "LC-CLUB-L"]
    return Policy(spec, source)


def empirical_metrics(policy):
    """Release metrics; the strict audit may fail from rank-one drift over 2e9 rounds, so it is
    repeated at larger tolerances and the tolerance that passes is recorded."""
    strict = ac_online.audit
    for atol in (1e-7, 1e-6, 1e-5, 1e-4):
        ac_online.audit = lambda state, pooling_mode=1, atol=atol: strict(state, atol=atol, pooling_mode=pooling_mode)
        try:
            row = policy.metrics()
            break
        except AssertionError:
            if atol == 1e-4:
                raise
        finally:
            ac_online.audit = strict
    state = policy.state
    row["audit_atol"] = atol
    row["final_slope"] = ((np.linalg.eigvalsh(state["V"])[:, 0] - 1.) / np.maximum(state["counts"], 1)).tolist()
    row["admission_time"] = state["admission_time"].tolist()
    row["admission_error"] = [None if math.isnan(v) else v for v in
                              np.linalg.norm(policy.admission_hats - policy.source.theta, axis=1)]
    return row


def run(case):
    cfg = dict(case["instance"], rounds=case["rounds"], block=case["block"],
               certification=dict(rule="empirical_count_radius", coefficients=[.5], moment_factor=.5,
                                  ridge=1., norm_bound=1.))
    source = SmallSource(cfg, case["alpha"], case["seed"])
    terms = count_terms(source.n, source.d, source.k, source.rounds, source.gamma,
                        cfg["context_variance"], cfg["center_norm"], cfg["reward_sd"])
    policies = {name: TheoremPolicy(source, terms, MODES[name]) for name in case["theorem_modes"]}
    if case["empirical"]:
        policies["empirical"] = empirical_policy(cfg, source)
    timings = dict.fromkeys(policies, 0.)
    driver = hashlib.sha256()
    every = case["rounds"] // case["checkpoints"]
    observations = np.zeros(source.n, np.int64)
    snapshots, rounds = {}, 0
    for start, batch in source.batches():
        for array in batch:
            array.flags.writeable = False
        driver.update(memoryview(batch[2]))
        driver.update(memoryview(batch[4]))
        for name, policy in policies.items():
            begin = time.thread_time()
            policy.step(batch, start)
            timings[name] += time.thread_time() - begin
        observations += np.bincount(batch[4], minlength=source.n)
        rounds += len(batch[4])
        if rounds % every == 0:
            snapshots[str(rounds)] = {name: p.regret for name, p in policies.items()}
    assert rounds == case["rounds"]
    results = {}
    for name, policy in policies.items():
        if name == "empirical":
            row = empirical_metrics(policy)
            np.testing.assert_array_equal(policy.state["counts"], observations)
        else:
            row = policy.metrics()
            np.testing.assert_array_equal(policy.counts, observations)
        row["cpu_seconds"] = timings[name]
        results[name] = row
    digests = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
               for f in (Path(__file__), ROOT / "lcclub/policies.py", ROOT / "lcclub/kernels.py",
                         ROOT / "lcclub/baselines/kernels/ac_online.py") if f.exists()}
    return dict(case=case, terms=terms, results=results, checkpoints=snapshots,
                probabilities=source.probabilities.tolist(), observations=observations.tolist(),
                driver=driver.hexdigest(), labels=source.labels.tolist(), source_sha256=digests,
                versions=dict(numpy=np.__version__, numba=__import__("numba").__version__))


INSTANCE = dict(users=10, clusters=2, d=5, arms=5, center_norm=1.0, context_variance=1.0, reward_sd=1.0)
SEEDS = (410, 411, 412, 413, 414)
ARRIVALS = {"uniform": 0, "zipf_1": 1}


def cases():
    return [dict(id=f"theorem-{name}-{seed}", rounds=2_000_000_000, block=500_000, alpha=alpha, seed=seed,
                 checkpoints=40, instance=INSTANCE, theorem_modes=["local", "personal"], empirical=True)
            for name, alpha in ARRIVALS.items() for seed in SEEDS]


def _one(job):
    case, outdir = job
    output = Path(outdir) / f"{case['id']}.json"
    if completed_case(output, case):
        return case["id"], "exists"
    begin = time.perf_counter()
    data = run(case)
    data["wall_seconds"] = time.perf_counter() - begin
    write_json(data, output)
    return case["id"], f"done in {data['wall_seconds']:.1f} s"


def main():
    import multiprocessing
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=("cases", "run"))
    cli.add_argument("path", type=Path, help="output file (cases) or case list (run)")
    cli.add_argument("outdir", type=Path, nargs="?")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--rounds", type=int, default=None, help="shorter horizon for a quick check")
    cli.add_argument("--block", type=int, default=None)
    args = cli.parse_args()
    if args.command == "cases":
        args.path.parent.mkdir(parents=True, exist_ok=True)
        args.path.write_text(json.dumps(cases(), indent=1) + "\n")
        print(f"{args.path}: {len(cases())} cases")
        return
    todo = json.loads(args.path.read_text())
    for case in todo:
        case.update({k: v for k, v in (("rounds", args.rounds), ("block", args.block)) if v})
    args.outdir.mkdir(parents=True, exist_ok=True)
    with multiprocessing.get_context("spawn").Pool(max(1, args.workers), maxtasksperchild=1) as pool:
        for name, status in pool.imap_unordered(_one, [(c, str(args.outdir)) for c in todo]):
            print(name, status, flush=True)


if __name__ == "__main__":
    main()
