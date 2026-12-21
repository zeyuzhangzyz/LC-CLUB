import numpy as np

from .common import validate_probabilities


def problem(n_users=100, gnorm=.15, rho=.35, n_clusters=5):
    
    if n_clusters not in (5, 10):
        raise ValueError("clusters must be five or ten in the H2/A4/B4 construction")
    if n_users < n_clusters or n_users % n_clusters:
        raise ValueError("n_users must be a positive multiple of clusters")
    center = np.eye(5) - np.ones((5, 5)) / 5
    values, vectors = np.linalg.eigh(center)
    vertices = vectors[:, values > 1e-8] * np.sqrt(5 / 4)
    rotation, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(4, 4)))
    vertices = vertices @ rotation
    if n_clusters == 10:
        
        
        vertices = np.concatenate((vertices, -vertices)) * np.sqrt(5 / 3)
    common = np.random.default_rng(999).normal(size=4)
    common *= gnorm / np.linalg.norm(common)

    labels = np.repeat(np.arange(n_clusters), n_users // n_clusters)
    theta = np.zeros((n_users, 10))
    theta[:, 0] = .25
    theta[:, 1] = .003
    theta[:, 2:6] = common
    theta[:, 6:] = rho * vertices[labels]

    
    theta[:, 0] = 1 / np.sqrt(2)
    theta[:, 1:] *= np.sqrt(1.8)
    gamma = rho * np.sqrt(2.5) * np.sqrt(1.8)
    return theta, labels, gamma


def make_menus(length, n_arms, seed):
    
    rng = np.random.default_rng(seed)
    contexts = np.zeros((length, n_arms, 10))
    contexts[:, :, 0] = np.sqrt(.1)
    contexts[:, :, 1] = np.sqrt(.1) * np.where(rng.random((length, n_arms)) < .5, -1., 1.)
    is_a = rng.random((length, n_arms)) < .5
    directions = rng.normal(size=(length, n_arms, 4))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    contexts[:, :, 2:6] = np.sqrt(.8) * directions * is_a[:, :, None]
    contexts[:, :, 6:10] = np.sqrt(.8) * directions * (~is_a)[:, :, None]
    contexts[:, :, 0] = 1 / np.sqrt(2)
    contexts[:, :, 1:] /= np.sqrt(1.8)
    return contexts


def _unit_sphere_menus(length, n_arms, dim, seed):
    
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(length, n_arms, dim))
    norms = np.linalg.norm(centers, axis=-1, keepdims=True)
    return centers / np.maximum(norms, np.finfo(float).tiny)


def smoothed_menus(
    length,
    n_arms,
    dim,
    arm_space,
    seed,
    noise_variance=0.1,
    center_norm=0.5,
    noise_clip=None,
):
    
    if length < 0 or n_arms < 1 or dim < 1:
        raise ValueError("invalid menu dimensions")
    if not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("noise_variance must be finite and nonnegative")
    if not np.isfinite(center_norm) or center_norm < 0:
        raise ValueError("center_norm must be finite and nonnegative")
    if noise_clip is not None and (not np.isfinite(noise_clip) or noise_clip <= 0):
        raise ValueError("noise_clip must be positive when supplied")

    if arm_space == "constructed_h2a4b4":
        centers = make_menus(length, n_arms, seed)
    elif arm_space == "augmented_unit_sphere":
        if dim < 2:
            raise ValueError("augmented unit sphere requires dimension at least two")
        centers = np.empty((length, n_arms, dim), dtype=np.float64)
        centers[:, :, 0] = 1 / np.sqrt(2)
        centers[:, :, 1:] = _unit_sphere_menus(length, n_arms, dim - 1, seed) / np.sqrt(2)
    elif arm_space == "gaussian_sphere":
        centers = _unit_sphere_menus(length, n_arms, dim, seed)
    elif arm_space == "gaussian_arm":
        centers = np.zeros((length, n_arms, dim), dtype=np.float64)
    elif arm_space == "gaussian_noncenter_arm":
        direction = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
        centers = np.broadcast_to(center_norm * direction, (length, n_arms, dim)).copy()
    else:
        raise ValueError(f"unknown smoothed arm space: {arm_space}")

    if noise_variance == 0:
        return centers
    noise_rng = np.random.default_rng(seed + 7919)
    noise = noise_rng.normal(
        loc=0.0,
        scale=np.sqrt(noise_variance),
        size=(length, n_arms, dim),
    )
    if noise_clip is not None:
        noise = np.clip(noise, -noise_clip, noise_clip)
    return centers + noise


def two_level_zipf_probabilities(labels, alpha, seed):
    
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Zipf alpha must be finite and nonnegative")
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("labels must be a nonempty one-dimensional array")
    members = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    if len({len(group) for group in members}) != 1:
        raise ValueError("two-level Zipf requires nonempty equal-size clusters")
    rng = np.random.default_rng(seed)
    cluster_weights = np.arange(1, len(members) + 1, dtype=float) ** (-alpha)
    cluster_weights /= cluster_weights.sum()
    local_weights = np.arange(1, len(members[0]) + 1, dtype=float) ** (-alpha)
    local_weights /= local_weights.sum()
    cluster_ranks = rng.permutation(len(members))
    probabilities = np.zeros(len(labels), dtype=float)
    for index, group in enumerate(members):
        ranked_agents = rng.permutation(group)
        probabilities[ranked_agents] = cluster_weights[cluster_ranks[index]] * local_weights
    return probabilities


def generate_arrivals(labels, length, alpha, seed,
                      arrival_model="uniform_cluster_then_within_cluster_zipf"):
    
    if length < 0 or not np.isfinite(alpha) or alpha < 0:
        raise ValueError("length and Zipf alpha must be nonnegative")
    if arrival_model == "two_level_zipf_random_ranks":
        probabilities = two_level_zipf_probabilities(labels, alpha, seed)
        return np.random.default_rng(seed + 1).choice(
            len(probabilities), size=length, p=probabilities
        )
    if arrival_model != "uniform_cluster_then_within_cluster_zipf":
        raise ValueError(f"unknown arrival model: {arrival_model}")
    members = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    if not members or len({len(group) for group in members}) != 1:
        raise ValueError("this protocol requires nonempty equal-size true clusters")
    rng = np.random.default_rng(seed)
    clusters = rng.integers(len(members), size=length)
    size = len(members[0])
    probabilities = np.arange(1, size + 1, dtype=float) ** (-alpha)
    probabilities /= probabilities.sum()
    ranks = rng.choice(size, size=length, p=probabilities)
    return np.array([members[c][r] for c, r in zip(clusters, ranks)], dtype=np.int64)


def batches(theta, labels, rounds, n_arms, alpha, seed, chunk=1000):
    
    users = generate_arrivals(labels, rounds, alpha, seed * 100000 + 5)
    feedback_rng = np.random.default_rng(seed * 100000 + 2)
    choice_rng = np.random.default_rng(seed * 100000 + 4)
    for start in range(0, rounds, chunk):
        length = min(chunk, rounds - start)
        X = make_menus(length, n_arms, seed * 10000 + start + 987654)
        batch_users = users[start:start + length]
        means = np.einsum("tkd,td->tk", X, theta[batch_users])
        validate_probabilities(means)
        draws = feedback_rng.random(length)
        choices = choice_rng.integers(n_arms, size=length)
        yield X, means, draws, choices, batch_users


def switch_visit_threshold(alpha, gap, max_visits):
    
    for count in range(1, max_visits + 1):
        error = np.sqrt((1 + np.log1p(count)) / (1 + count))
        if alpha * error <= gap / 4:
            return count
    return max_visits + 1
