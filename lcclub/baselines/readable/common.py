import numpy as np


def beta(count, t, d):
    
    return np.sqrt(d * np.log1p(count / d) + 4 * np.log(max(1, t)) + np.log(2)) + 1


def radius(count):
    
    return np.sqrt((1 + np.log1p(count)) / (1 + count))


def stable_argmax(scores):
    
    best = max(scores)
    tolerance = 1e-12 * max(1., abs(best))
    for arm, score in enumerate(scores):
        if score >= best - tolerance:
            return arm


def choose_arm(contexts, inverse, theta, exploration, quadratic_bonus=False):
    
    scores = []
    for x in contexts:
        variance = max(0., x @ inverse @ x)
        width = variance if quadratic_bonus else np.sqrt(variance)
        scores.append(x @ theta + exploration * width)
    return stable_argmax(scores)


def certificate_radius(V, n_users, R=.5, S=1., delta=.05):
    
    smallest_eigenvalue = np.linalg.eigvalsh(V)[0]
    logdet = np.linalg.slogdet(V)[1]
    noise = R * np.sqrt(max(0., logdet + 2 * np.log(4 * n_users / delta)))
    return noise / np.sqrt(smallest_eigenvalue) + S / smallest_eigenvalue


def validate_probabilities(means):
    means = np.asarray(means)
    if not np.all(np.isfinite(means)) or np.any(means < 0) or np.any(means > 1):
        raise ValueError("Bernoulli means must be finite and in [0, 1]; no clipping")
