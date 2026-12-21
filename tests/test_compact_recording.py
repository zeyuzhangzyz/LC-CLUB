import json

import numpy as np
import pytest

from lcclub.environment import Source
from lcclub.policies import Policy, policy_specs
from lcclub.recording import snapshot_state
from tests.test_recording import recorded_config


def expected_fields(spec):
    fields = {'theta'}
    if spec['kind'] in ('ac', 'club', 'uniclub'):
        fields.add('graph_bits')
    if spec['kind'] != 'ac':
        fields.add('cluster_ids')
    return fields


def test_each_algorithm_exports_only_requested_arrays_at_their_compact_sizes():
    source = Source(recorded_config(users=1000), 1.5, 10)
    for spec in policy_specs(source.config, source):
        policy = Policy(spec, source)
        data = snapshot_state(policy, 0)
        assert set(data) == expected_fields(spec)
        assert data['theta'].dtype == np.float64 and data['theta'].nbytes == 80_000
        if 'graph_bits' in data:
            assert data['graph_bits'].dtype == np.uint8 and data['graph_bits'].nbytes == 125_000
        if 'cluster_ids' in data:
            assert data['cluster_ids'].dtype == np.int32 and data['cluster_ids'].nbytes == 4_000


def test_graph_round_trip_preserves_direct_edges_diagonal_and_partial_last_byte():
    from lcclub.recording import unpack_graph
    adjacency = np.array([[False, True, False], [True, False, True], [False, True, True]])
    
    packed = np.packbits(adjacency.ravel(), bitorder='little')
    np.testing.assert_array_equal(packed, [170, 1])
    np.testing.assert_array_equal(unpack_graph(packed, 3), adjacency)
    with pytest.raises(ValueError):
        unpack_graph(packed[:1], 3)


def test_compact_runner_has_no_hidden_full_state_arrivals_or_duplicate_curve(tmp_path):
    from lcclub import runner
    cfg = recorded_config()
    cfg['recording']['schema_version'] = 3
    runner.run_case(cfg, 1.5, 10, tmp_path)
    directory = tmp_path / 'alpha_1.5/seed_10'
    meta = json.loads((directory / 'recording.json').read_text())
    assert meta['schema_version'] == 3
    assert not (directory / 'environment.npz').exists()
    assert not (directory / 'trajectory.csv').exists()
    assert 'counts' not in json.loads((directory / 'case.json').read_text())
    assert {p.name for p in directory.glob('*.npz')} == {'initial_environment.npz'}
    with np.load(directory / 'initial_environment.npz') as initial:
        assert set(initial.files) == {'theta', 'cluster_ids'}
        assert initial['theta'].dtype == np.float64
        assert initial['cluster_ids'].dtype == np.int32
    for identity, details in meta['policies'].items():
        for t in meta['snapshots_completed']:
            with np.load(directory / details['snapshot_pattern'].format(round=t)) as snapshot:
                assert set(snapshot.files) == expected_fields(details['spec'])


