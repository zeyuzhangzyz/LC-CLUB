"""CLUB's deletion test for neighbours without observations (option test_unseen)."""
import numpy as np

from lcclub.baselines.kernels import club_experiment as club


def prune(norm, test_unseen):
    adj = np.ones((2, 2), dtype=np.bool_)
    hats = np.zeros((2, 3))
    hats[0, 0] = norm
    counts = np.array([10_000, 0], dtype=np.int64)
    club._prune_edges(0, 1., adj, hats, counts, 0., .05, 1., test_unseen)
    return bool(adj[0, 1])


def test_unseen_neighbours():
    width = 1. + club._radius(10_000)  # alpha (CB_i + CB at T = 0) with alpha = 1
    assert prune(width * 1.01, 0) and prune(width * .99, 0)
    assert not prune(width * 1.01, 1) and prune(width * .99, 1)


def test_policy_spec():
    from lcclub.policies import policy_specs
    from lcclub.environment import Source
    import json
    from pathlib import Path
    config = json.loads((Path(__file__).resolve().parents[1] / 'campaigns/configs/main/'
                         'unit_sphere-zipf_0-seed10-LinUCB.json').read_text())
    config.pop('selected_policy_ids', None)
    config['club_test_unseen'] = True
    specs = {s['policy_id']: s for s in policy_specs(config, Source(dict(config, rounds=1000), 0, 10))}
    assert specs['CLUB-unseen']['test_unseen'] == 1 and 'test_unseen' not in specs['CLUB']
