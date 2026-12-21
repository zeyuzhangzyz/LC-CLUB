import json
from pathlib import Path

import numpy as np
import pytest

from lcclub.environment import Source

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('space', ['unit_sphere', 'constructed_h2a4b4', 'augmented_unit_sphere'])
def test_adjacent_seeds_do_not_reuse_shifted_context_blocks(space):
    cfg = json.loads((ROOT / 'configs' / f'{space}_sine.json').read_text())
    cfg.update(rounds=11_000, arrival={'model': 'zipf'})
    first = list(Source(cfg, 0., 10).batches())
    second = next(Source(cfg, 0., 11).batches())[1]
    assert not np.array_equal(first[10][1][0], second[0])


@pytest.mark.parametrize('law', ['zipf', 'sine'])
def test_replay_and_longer_horizon_preserve_every_input_prefix(law):
    cfg = json.loads((ROOT / 'configs/unit_sphere_sine.json').read_text())
    if law == 'zipf':
        cfg.pop('arrival')
    cfg['rounds'] = 2000
    short = Source(cfg, .5, 10)
    replay = Source(cfg, .5, 10)
    longer = Source(dict(cfg, rounds=3000), .5, 10)
    for a, b, c in zip(short.batches(), replay.batches(), longer.batches()):
        assert a[0] == b[0] == c[0]
        for x, y, z in zip(a[1], b[1], c[1]):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(x, z)


def test_unknown_rng_protocol_is_rejected():
    cfg = json.loads((ROOT / 'configs/unit_sphere_sine.json').read_text())
    cfg.update(rounds=10, rng_protocol='unknown')
    with pytest.raises(ValueError, match='rng_protocol'):
        Source(cfg, 0., 10, generate_users=False)
