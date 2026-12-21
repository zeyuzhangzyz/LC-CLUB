import numpy as np

RNG_PROTOCOL = 'seedsequence'
STREAM_IDS = dict(arrival_order=0, arrival_sample=1, contexts=2,
                  context_noise=3, rewards=4, uniform_arms=5, theta_rotation=6)


def stream_seed(seed, role, block_start=0):
    
    return np.random.SeedSequence(seed, spawn_key=(2, STREAM_IDS[role], block_start))
