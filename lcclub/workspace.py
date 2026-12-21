"""Reusable workspaces for LC-CLUB's per-round numerical work.

These helpers retain the frozen scalar UCB accumulation, BLAS matrix-vector
products, rank-one update arithmetic and tie rule. They change only temporary
array allocation. Workspaces belong to one kernel call, so concurrent
learners never share mutable scratch storage. No fastmath is enabled.
"""
# Adapted from experiments/paper_center_dbscan_20261004/fast_center.py.
import numpy as np
from numba import njit

from lcclub.baselines.kernels.binary_protocol import stable_argmax


@njit(cache=True)
def choose_arm(contexts, inverse, estimate, beta, scores):
    """Write the original linear-UCB scores into caller-owned storage."""
    # Let LLVM unroll the ten-dimensional benchmark without changing the sum order.
    if contexts.shape[1] == 10:
        return _choose(contexts, inverse, estimate, beta, scores, 10)
    return _choose(contexts, inverse, estimate, beta, scores, contexts.shape[1])


@njit(cache=True, inline="always")
def _choose(contexts, inverse, estimate, beta, scores, d):
    k = contexts.shape[0]
    for arm in range(k):
        prediction = 0.
        variance = 0.
        for row in range(d):
            prediction += contexts[arm, row] * estimate[row]
            if contexts[arm, row] != 0.:
                projected = 0.
                for col in range(d):
                    projected += inverse[row, col] * contexts[arm, col]
                variance += contexts[arm, row] * projected
        scores[arm] = prediction + beta * np.sqrt(max(0., variance))
    return stable_argmax(scores)


@njit(cache=True)
def fill_observation(x, reward, xx, xy):
    """Compute the same outer product and reward vector without allocating."""
    for row in range(len(x)):
        xy[row] = x[row] * reward
        for col in range(len(x)):
            xx[row, col] = x[row] * x[col]


@njit(cache=True)
def rank1(inverse, x, work):
    """Original Sherman-Morrison update, preserving multiply/divide order."""
    np.dot(inverse, x, work)
    denominator = 1. + np.dot(x, work)
    for row in range(len(x)):
        for col in range(len(x)):
            inverse[row, col] -= (work[row] * work[col]) / denominator


@njit(cache=True)
def update_private_statistics(user, x, xx, xy, V, inv, b, counts, hats, Bcounts, work):
    """Add one private observation using the same update and B-block test."""
    V[user] += xx
    b[user] += xy
    counts[user] += 1
    rank1(inv[user], x, work)
    np.dot(inv[user], b[user], hats[user])
    if x.shape[0] >= 10 and np.sum(x[6:10] ** 2) > .4:
        Bcounts[user] += 1


@njit(cache=True)
def allocate(k, d):
    return np.empty(k), np.empty(d), np.empty((d, d)), np.empty(d), np.empty(d)
