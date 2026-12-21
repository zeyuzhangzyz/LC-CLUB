"""The noisy main-text spaces: the arms of the raw sphere or the constructed space, from the same menu stream,
plus N(0, v I) noise from the context_noise stream. Arrivals and preferences are those of the base space."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from lcclub.environment import Source
from lcclub.randomness import stream_seed

ROOT = Path(__file__).resolve().parents[1]
CASES = [('unit_sphere', 'perturbed_unit_sphere', 1.0, 0.1), ('constructed_h2a4b4', 'perturbed_constructed', 0.5, 1 / 18)]


def configs(base_space, noisy_space, reward_sd, variance=0.1, rounds=3000):
    base = json.loads((ROOT / 'configs' / f'{base_space}_zipf_1.json').read_text())
    base.update(rounds=rounds, block=1000)
    noisy = dict(base, arm_space=noisy_space, context_variance=variance, reward_model='gaussian', reward_sd=reward_sd)
    return base, noisy


@pytest.mark.parametrize('base_space,noisy_space,reward_sd,base_lambda', CASES)
def test_noisy_space_adds_noise_to_the_base_arms(base_space, noisy_space, reward_sd, base_lambda):
    base_cfg, noisy_cfg = configs(base_space, noisy_space, reward_sd)
    base, noisy = Source(base_cfg, 1.0, 12), Source(noisy_cfg, 1.0, 12)
    assert np.array_equal(base.users, noisy.users)
    assert np.array_equal(base.theta, noisy.theta) and noisy.gamma == base.gamma
    assert math.isclose(noisy.lambda_x, base_lambda + 0.1, rel_tol=0, abs_tol=1e-15)
    assert noisy.reward_mode == 0
    for (start, b), (start2, n) in zip(base.batches(), noisy.batches()):
        assert start == start2
        Xb, Xn = b[0], n[0]
        noise = np.random.default_rng(stream_seed(12, 'context_noise', start)).normal(0., math.sqrt(0.1), Xb.shape)
        assert np.array_equal(Xn, Xb + noise)
        assert np.allclose(n[1], np.einsum('tkd,td->tk', Xn, noisy.theta[n[4]]))
        assert np.array_equal(b[3], n[3]) and np.array_equal(b[4], n[4])


@pytest.mark.parametrize('base_space,noisy_space,reward_sd,base_lambda', CASES)
def test_noisy_space_second_moment(base_space, noisy_space, reward_sd, base_lambda):
    _, cfg = configs(base_space, noisy_space, reward_sd, rounds=40000)
    X = np.concatenate([batch[0].reshape(-1, 10) for _, batch in Source(cfg, 1.0, 3).batches()])
    smallest = np.linalg.eigvalsh(X.T @ X / len(X)).min()
    assert abs(smallest - (base_lambda + 0.1)) < 0.01


def test_noisy_spaces_reject_bernoulli_and_zero_variance():
    _, cfg = configs('constructed_h2a4b4', 'perturbed_constructed', 0.5)
    with pytest.raises(ValueError):
        Source(dict(cfg, reward_model='bernoulli'), 1.0, 1)
    with pytest.raises(ValueError):
        Source(dict(cfg, context_variance=0.0), 1.0, 1)
