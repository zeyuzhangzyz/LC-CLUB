"""One case = one (setting, seed) with a list of policies that share all input streams.

A case is a JSON object:

    {"id": "...", "space": "unit_sphere" | "constructed_h2a4b4" | "augmented_unit_sphere"
                            | "perturbed_h2a4" | "pllm",
     "arrival": "zipf_0" | "zipf_0p5" | "zipf_1" | "zipf_1p5" | "sine",
     "seed": int, "users": int, "rounds": int,
     "policies": [candidate, ...],
     "pllm_group": "exact200" | "exact1000"          (space "pllm" only),
     "epsilon": float                                 (within-cluster heterogeneity, optional),
     "extra_snapshots": [round, ...]                  (optional; the fifths of T are always recorded)}

A candidate is {"id": name, "family": F, ...} with

    LinUCB, Oracle                          no parameter
    CLUB                                    alpha, test_unseen (0 or 1)
    SCLUB                                   alpha, alpha_p
    UniCLUB-R                               deletion_factor, exploration_factor (released-code rule)
    LC-CLUB-U, LC-CLUB-L                    coefficient (C of Eq. (12)); optional diversity (factor on
                                            lambda_hat = lambda_x / 2) and gap_multiplier (gap input
                                            gap_multiplier * gamma)
    LC-CLUB-L-PW                            coefficient: LC-CLUB-L with pairwise provisional pools
    Phase-LC-CLUB-L                         coefficient, phase_alpha (zeta of the paper; default 2)
    theorem                                 Theorem 3's configuration (space perturbed_h2a4 only)

The setting is that of the main configuration configs/<space>_<arrival>.json (for pllm, the
PersonalLLM campaign configuration of the group), with users, rounds and seed taken from the case.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from lcclub.environment import Source
from lcclub.policies import Policy, edge_metrics, policy_specs
from lcclub.runner import prepare_batch

from .pairwise import PairwisePolicy
from .policies import NativePolicy, ReleasedUniCLUB, TheoremPersonal

ROOT = Path(__file__).resolve().parents[2]
HETEROGENEITY_STREAM = (2, 103, 0)   # dedicated stream; the input streams of lcclub use ids 0-6


def config_for(case):
    """Configuration of the case's setting, restricted to its seed, users and horizon."""
    if case["space"] == "pllm":
        path = ROOT / "campaigns" / "configs" / "pllm" / f"{case['pllm_group']}-{case['arrival']}-seed10-LC-CLUB-L_C0.5.json"
        cfg = json.loads(path.read_text())
        if cfg["users"] != case["users"] or case["rounds"] > cfg["rounds"]:
            raise ValueError("PersonalLLM case differs from its group's configuration")
        if not (ROOT / cfg["pllm_catalog"]).exists():
            raise FileNotFoundError(f"{cfg['pllm_catalog']} is missing; see the README (PersonalLLM data)")
    else:
        space = "unit_sphere" if case["space"] == "perturbed_h2a4" else case["space"]
        cfg = json.loads((ROOT / "configs" / f"{space}_{case['arrival']}.json").read_text())
        if case["space"] == "perturbed_h2a4":
            cfg.update(arm_space="perturbed_h2a4", center_norm=1., context_variance=.1,
                       reward_model="gaussian", reward_sd=1.)
    cfg.pop("selected_policy_ids", None)
    cfg.pop("recording", None)
    cfg.update(rounds=case["rounds"], users=case["users"], seeds=[case["seed"]], workers=1)
    return cfg


def _spec(cfg, source, family, coefficient=None, diversity=1., gap_multiplier=1., phase_alpha=None):
    cert = dict(cfg["certification"])
    if coefficient is not None:
        cert.update(coefficients=[coefficient], moment_factor=cert["moment_factor"] * diversity,
                    gap_multiplier=gap_multiplier)
    altered = dict(cfg, certification=cert)
    if phase_alpha is not None:
        altered["phase"] = dict(alpha=float(phase_alpha))
    spec, = [p for p in policy_specs(altered, source) if p["method"] == family]
    return spec


class TrackedPhase(Policy):
    """Count cross-cluster edges at block ends for Table 5. Labels never enter a decision."""

    def __init__(self, spec, source, *args, **kwargs):
        super().__init__(spec, source, *args, **kwargs)
        labels = np.asarray(source.labels)
        self._cross = labels[:, None] != labels[None, :]
        self.cross_by_stage = np.zeros(len(self.stage_starts), np.int64)
        self.cross_first, self.cross_last, self.cross_blocks, self.blocks = -1, -1, 0, 0

    def step(self, batch, start, trace=False, regret_trace=None):
        actions = super().step(batch, start, trace, regret_trace)
        pairs = int(np.count_nonzero(self.state['adj'] & self._cross)) // 2
        stage = int(self.stage[0])
        self.blocks += 1
        if pairs:
            end = start + len(batch[-1])
            self.cross_by_stage[stage] = max(self.cross_by_stage[stage], pairs)
            self.cross_blocks += 1
            self.cross_last = end
            if self.cross_first < 0:
                self.cross_first = end
        return actions

    def metrics(self):
        result = super().metrics()
        result.update(cross_pairs_max_by_stage=self.cross_by_stage.tolist(),
                      cross_pairs_first_round=self.cross_first if self.cross_first >= 0 else None,
                      cross_pairs_last_round=self.cross_last if self.cross_last >= 0 else None,
                      blocks_ending_with_cross_pairs=self.cross_blocks, blocks=self.blocks,
                      stage_starts=self.stage_starts.tolist(), stage_gammas=self.stage_gammas.tolist(),
                      stage_counts=self.stage_counts.tolist())
        return result


def make_policy(candidate, cfg, source):
    family = candidate["family"]
    if family == "theorem":
        return TheoremPersonal(cfg, source)
    if family == "UniCLUB-R":
        return ReleasedUniCLUB(source, candidate["deletion_factor"], candidate["exploration_factor"])
    if family == "LC-CLUB-L-PW":
        return PairwisePolicy(_spec(cfg, source, "LC-CLUB-L", candidate["coefficient"]), source, mode=1)
    if family in ("LC-CLUB-L", "LC-CLUB-U"):
        return Policy(_spec(cfg, source, family, candidate["coefficient"], candidate.get("diversity", 1.),
                            candidate.get("gap_multiplier", 1.)), source)
    if family == "Phase-LC-CLUB-L":
        return TrackedPhase(_spec(cfg, source, family, candidate["coefficient"],
                                  phase_alpha=candidate.get("phase_alpha", 2.)), source)
    spec = _spec(cfg, source, family)
    if family == "CLUB":
        return NativePolicy(dict(spec, alpha=candidate["alpha"], test_unseen=candidate.get("test_unseen", 0)), source)
    if family == "SCLUB":
        return NativePolicy(dict(spec, alpha=candidate["alpha"], alpha_p=candidate["alpha_p"]), source)
    if family in ("LinUCB", "Oracle"):
        return Policy(spec, source)
    raise ValueError(f"unknown family {family!r}")


def heterogeneity_offsets(source):
    """Offsets r_i v_i: v_i uniform on the unit sphere of R^d, r_i uniform on [0, 1], shared across epsilon."""
    rng = np.random.default_rng(np.random.SeedSequence(source.seed, spawn_key=HETEROGENEITY_STREAM))
    v = rng.standard_normal((source.n, source.d))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = rng.uniform(0., 1., source.n)
    return r[:, None] * v


def perturb(source, epsilon):
    """theta_i = theta^j + epsilon r_i v_i for agent i of cluster j; the algorithms' inputs are unchanged."""
    if epsilon:
        source.theta = np.ascontiguousarray(source.theta + epsilon * heterogeneity_offsets(source))


def pair_metrics(adj, theta, labels, gamma):
    """Certified pairs, pairs of agents more than gamma/2 apart, and pairs across nominal clusters."""
    i, j = np.triu_indices(len(labels), 1)
    edge = adj[i, j].astype(bool)
    dist = np.linalg.norm(theta[i] - theta[j], axis=1)
    return dict(pairs=int(edge.sum()), far_pairs=int(np.sum(edge & (dist > gamma / 2))),
                cross_nominal_pairs=int(np.sum(edge & (labels[i] != labels[j]))))


def _metrics(candidate, policy, source):
    try:
        return policy.metrics()
    except AssertionError:
        if candidate["family"] != "SCLUB":
            raise
        # SCLUB's final-state audit is sensitive to rank-one drift over long runs; repeat it at 1e-6.
        from lcclub.baselines.kernels import sclub_experiment as sc
        sc.audit(policy.state, atol=1e-6)
        groups = policy.state["groups"]
        return dict(method="SCLUB", regret=policy.regret, audit_tolerance=1e-6,
                    edge_semantics="effective_pool_pairs",
                    **edge_metrics(groups[:, None] == groups[None, :], source.labels))


def run_case(case, progress=False):
    cfg = config_for(case)
    source = Source(cfg, cfg["alphas"][0], case["seed"])
    epsilon = float(case.get("epsilon", 0.))
    perturb(source, epsilon)
    policies = [make_policy(p, cfg, source) for p in case["policies"]]
    timings = [0.] * len(policies)
    stream, driver = hashlib.sha256(), hashlib.sha256()
    batches = iter(source.batches())
    observations = np.bincount(source.users, minlength=source.n)
    T = case["rounds"]
    marks = {k * T // 5 for k in range(1, 6)} | set(case.get("extra_snapshots", ()))
    rounds, checkpoints = 0, {}
    while True:
        item, _, _ = prepare_batch(batches, stream, driver)
        if item is None:
            break
        start, batch = item
        assert start == rounds
        rounds += len(batch[-1])
        for index, policy in enumerate(policies):
            begin = time.thread_time()
            policy.step(batch, start)
            timings[index] += time.thread_time() - begin
        if progress and rounds % max(T // 20, 1) == 0:
            print(f"{case['id']}: {rounds}/{T}", file=sys.stderr, flush=True)
        if rounds in marks:
            checkpoints[str(rounds)] = {c["id"]: p.regret for c, p in zip(case["policies"], policies)}
    assert rounds == T and str(T) in checkpoints
    results = []
    for candidate, policy, cpu in zip(case["policies"], policies, timings):
        counts = policy.counts if candidate["family"] == "theorem" else policy.state["counts"]
        np.testing.assert_array_equal(counts, observations)
        row = dict(_metrics(candidate, policy, source), id=candidate["id"], family=candidate["family"],
                   candidate=candidate, cpu_seconds=cpu)
        if "epsilon" in case and policy.spec.get("kind") == "ac":
            row.update(pair_metrics(policy.state["adj"], source.theta, np.asarray(source.labels), source.gamma))
        assert math.isfinite(row["regret"]) and row["regret"] >= 0.
        results.append(row)
    return dict(case=case, results=results, checkpoints=checkpoints, max_own_count=int(observations.max()),
                stream=stream.hexdigest(), driver=driver.hexdigest(),
                theta=hashlib.sha256(source.theta.tobytes()).hexdigest(),
                labels=hashlib.sha256(np.asarray(source.labels).tobytes()).hexdigest())


def completed_case(path, case):
    """Resume a completed case only if its inputs and final checkpoint match."""
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    if data.get("case") != case:
        raise ValueError(f"{path} has different settings. Use a separate output directory.")
    final = data.get("checkpoints", {}).get(str(case["rounds"]))
    rows = data.get("results")
    if not rows or not final or len(rows) != len(final):
        raise ValueError(f"Incomplete case in {path}. Check the file before restarting.")
    return True


def write_json(data, path):
    temp = Path(path).with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(data, f, indent=1, allow_nan=False,
                  default=lambda x: x.item() if hasattr(x, "item") else x.tolist() if hasattr(x, "tolist") else str(x))
        f.write("\n")
    temp.replace(path)


def scale(case, users=None, rounds=None):
    """A copy of the case with fewer users or rounds, for quick checks (results are not those of the paper)."""
    out = dict(case)
    if users:
        if case["space"] == "pllm":
            raise ValueError("PersonalLLM cases keep the users of their group")
        if users % 10:
            raise ValueError("users must be a multiple of the 10 clusters")
        out["users"] = users
    if rounds:
        if rounds % 5000:
            raise ValueError("rounds must be a multiple of 5000 (the fifths of T fall on 1000-round blocks)")
        # Extra snapshots keep their position relative to the horizon (e.g. 99M of 100M -> 0.99 T).
        out["rounds"] = rounds
        out["extra_snapshots"] = sorted({max(1000, int(r / case["rounds"] * rounds / 1000) * 1000)
                                         for r in case.get("extra_snapshots", ())} - {rounds})
    return out
