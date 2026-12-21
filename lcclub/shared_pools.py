import numpy as np
from numba import njit

from .workspace import rank1

POOL_CACHE_MODE = 'identical_closed_neighborhoods_power_of_two'


@njit(cache=True)
def materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count):
    
    for user in range(len(pool_owner)):
        owner = pool_owner[user]
        if owner != user:
            pool_V[user] = pool_V[owner]
            pool_inv[user] = pool_inv[owner]
            pool_b[user] = pool_b[owner]
            pool_count[user] = pool_count[owner]


@njit(cache=True)
def refresh_identical_pools(admitted, adj, pool_owner, pool_V, pool_inv, pool_b, pool_count):
    
    materialize_pools(pool_owner, pool_V, pool_inv, pool_b, pool_count)
    for user in range(len(pool_owner)):
        pool_owner[user] = user
        if not admitted[user]:
            continue
        for other in range(user):
            if not admitted[other] or not adj[user, other]:
                continue
            equal = True
            for neighbor in range(len(pool_owner)):
                in_user_pool = neighbor == user or adj[user, neighbor]
                in_other_pool = neighbor == other or adj[other, neighbor]
                if in_user_pool != in_other_pool:
                    equal = False
                    break
            if equal:
                pool_owner[user] = pool_owner[other]
                break


@njit(cache=True)
def split_groups_after_admission(new_user, adj, pool_owner):
    
    # Within each old class the new edge bit is the only possible split.
    # Reading entry user before its first write preserves the old class id.
    first = np.full(2 * len(pool_owner), -1, np.int64)
    for user in range(len(pool_owner)):
        key = 2 * pool_owner[user] + int(adj[user, new_user])
        if first[key] < 0:
            first[key] = user
        pool_owner[user] = first[key]


@njit(cache=True)
def admitted_owners(admitted, pool_owner):
    """Only certified representatives can receive a certified user's record."""
    out = np.empty(len(admitted), np.int64)
    size = 0
    if pool_owner is not None:
        for i in range(len(admitted)):
            if admitted[i] and pool_owner[i] == i:
                out[size] = i
                size += 1
    return out[:size]


@njit(cache=True)
def add_observation_to_distinct_pools(
    user, x, xx, xy, adj, pool_owner, shared_V, shared_b, shared_count,
    pool_V, pool_inv, pool_b, pool_count, recipients=None, work=None,
):
    
    shared_V[user] += xx
    shared_b[user] += xy
    shared_count[user] += 1
    if work is None:
        work = np.empty(len(x))
    size = len(pool_owner) if recipients is None else len(recipients)
    for idx in range(size):
        owner = idx if recipients is None else recipients[idx]
        if (recipients is not None or pool_owner[owner] == owner) and (owner == user or adj[owner, user]):
            pool_V[owner] += xx
            pool_b[owner] += xy
            pool_count[owner] += 1
            rank1(pool_inv[owner], x, work)
