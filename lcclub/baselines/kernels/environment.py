import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score


def problem(N=100, gnorm=.65, rho=.12):
    
    if N % 5:
        raise ValueError('N must be divisible by five')

    center = np.eye(5) - np.ones((5, 5)) / 5
    values, vectors = np.linalg.eigh(center)
    vertices = vectors[:, values > 1e-8] * np.sqrt(5 / 4)
    rotation, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(4, 4)))
    vertices = vertices @ rotation

    common = np.random.default_rng(999).normal(size=4)
    common *= gnorm / np.linalg.norm(common)
    labels = np.repeat(np.arange(5), N // 5)
    theta = np.zeros((N, 10))
    theta[:, 0] = .25
    theta[:, 1] = .003
    theta[:, 2:6] = common
    theta[:, 6:] = rho * vertices[labels]
    return theta, labels, rho * np.sqrt(2.5)


def make_menus(T, K, seed):
    
    rng = np.random.default_rng(seed)
    menus = np.zeros((T, K, 10), dtype=np.float64)
    menus[:, :, 0] = np.sqrt(.1)
    menus[:, :, 1] = np.sqrt(.1) * np.where(rng.random((T, K)) < .5, -1., 1.)
    is_a = rng.random((T, K)) < .5
    directions = rng.normal(size=(T, K, 4))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    menus[:, :, 2:6] = np.sqrt(.8) * directions * is_a[:, :, None]
    menus[:, :, 6:10] = np.sqrt(.8) * directions * (~is_a)[:, :, None]
    return menus


def cluster_labels(estimates, threshold):
    
    distances = np.linalg.norm(
        estimates[:, None, :] - estimates[None, :, :], axis=-1
    )
    _, labels = connected_components(distances < threshold, directed=False)
    return labels


def metrics(V, inv, b, true_labels, theta, gamma):
    
    estimates = np.einsum('nij,nj->ni', inv, b)
    inferred = cluster_labels(estimates, gamma / 2)
    pairs = np.triu_indices(len(b), 1)
    same = true_labels[pairs[0]] == true_labels[pairs[1]]
    predicted_same = inferred[pairs[0]] == inferred[pairs[1]]
    true_positive = np.sum(same & predicted_same)
    false_positive = np.sum(~same & predicted_same)
    false_negative = np.sum(same & ~predicted_same)
    result = dict(
        ARI=adjusted_rand_score(true_labels, inferred),
        F1=2 * true_positive / max(2 * true_positive + false_positive + false_negative, 1),
        n_clusters=len(np.unique(inferred)),
        lambda_full=float(np.median(np.linalg.eigvalsh(V)[:, 0])),
        lambda_B=float(np.median(np.linalg.eigvalsh(V[:, 6:, 6:])[:, 0])),
        min_B_schur=float(np.median(1 / np.linalg.eigvalsh(inv[:, 6:, 6:])[:, -1])),
        error_full=float(np.median(np.linalg.norm(estimates - theta, axis=1))),
        error_B=float(np.median(np.linalg.norm(estimates[:, 6:] - theta[:, 6:], axis=1))),
    )
    return result, inferred
