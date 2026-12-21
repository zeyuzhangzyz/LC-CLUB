import csv
import json
from pathlib import Path

import numpy as np

from .recording import REGRET_SCHEDULE, load_regret, load_regret_curve, regret_rounds, unpack_graph


def audit_case(directory):
    directory = Path(directory)
    meta = json.loads((directory / 'recording.json').read_text())
    if meta['schema_version'] in (2, 3):
        return audit_compact_case(directory, meta)
    if meta['schema_version'] != 1:
        raise ValueError('unsupported recording schema')
    if meta['status'] != 'complete' or meta['valid_through_round'] != meta['horizon']:
        raise ValueError('audit requires a completed recording')
    if meta['snapshots_requested'] != meta['snapshots_completed']:
        raise ValueError('missing snapshots')
    with np.load(directory / 'initial_environment.npz') as data:
        truth, labels, probabilities = data['theta_true'], data['labels'], data['probabilities']
        assert not data['counts'].any()
    with np.load(directory / 'environment.npz') as data:
        arrivals, final_counts = data['users'], data['counts']
        np.testing.assert_array_equal(data['theta'], truth)
        np.testing.assert_array_equal(data['labels'], labels)
        np.testing.assert_array_equal(data['probabilities'], probabilities)
    results = {r['policy_id']: r for r in json.loads((directory / 'results.json').read_text())}
    series = {identity: load_regret(directory, identity) for identity in meta['policies']}
    total_values = 0
    for identity, array in series.items():
        assert array.dtype == np.float64 and array.shape == (meta['horizon'] + 1,)
        assert array[0] == 0. and array[-1] == results[identity]['regret']
        previous = 0.
        for start in range(0, len(array), 1_000_000):
            block = array[start:start + 1_000_000]
            assert np.isfinite(block).all() and block[0] >= previous
            assert np.all(np.diff(block) >= 0.)
            previous = block[-1]
            total_values += len(block)
    curve_rows = 0
    with (directory / 'trajectory.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            assert series[row['policy_id']][int(row['t'])] == float(row['regret'])
            curve_rows += 1
    counts = np.zeros(meta['users'], np.int64)
    last, snapshots = 0, 0
    for t in meta['snapshots_completed']:
        counts += np.bincount(arrivals[last:t], minlength=meta['users'])
        for identity, policy in meta['policies'].items():
            with np.load(directory / policy['snapshot_pattern'].format(round=t)) as state:
                assert int(state['round']) == t
                assert state['cumulative_regret'] == series[identity][t]
                np.testing.assert_array_equal(state['counts'], counts)
                np.testing.assert_array_equal(state['user_frequencies'], counts / t if t else counts)
                np.testing.assert_array_equal(state['theta_private'], state['hats'])
                np.testing.assert_allclose(np.matmul(state['inv'], state['b'][..., None])[..., 0],
                                           state['theta_private'], atol=1e-8)
                np.testing.assert_allclose(np.linalg.solve(state['decision_V'], state['decision_b'][..., None])[..., 0],
                                           state['theta_decision'], atol=1e-8)
                kind = policy['spec']['kind']
                if kind == 'ac':
                    expected = state['adj'] | np.eye(meta['users'], dtype=bool)
                    np.testing.assert_array_equal(state['adj'], state['adj'].T)
                    assert not np.any(state['adj'][~state['admitted']])
                else:
                    groups = state['groups']
                    expected = groups[:, None] == groups[None, :]
                    assert len(state['set_members']) == meta['users']
                    np.testing.assert_array_equal(np.sort(state['set_members']), np.arange(meta['users']))
                    for index, group in enumerate(state['set_ids']):
                        members = state['set_members'][state['set_indptr'][index]:state['set_indptr'][index + 1]]
                        np.testing.assert_array_equal(members, np.flatnonzero(groups == group))
                np.testing.assert_array_equal(state['pool_membership'], expected)
            snapshots += 1
        last = t
    np.testing.assert_array_equal(counts, final_counts)
    return dict(status='passed', users=meta['users'], horizon=meta['horizon'],
                policies=len(series), snapshot_files=snapshots, regret_values=total_values,
                curve_endpoints=curve_rows, seed_lineage=meta['seed_lineage'])


def audit_compact_case(directory, meta):
    if meta['status'] != 'complete' or meta['valid_through_round'] != meta['horizon']:
        raise ValueError('audit requires a completed recording')
    if meta['snapshots_requested'] != meta['snapshots_completed']:
        raise ValueError('missing snapshots')
    n, d = meta['users'], meta['d']
    assert {p.name for p in directory.glob('*.npz')} == {'initial_environment.npz'}
    assert not (directory / 'environment.npz').exists()
    assert not (directory / 'trajectory.csv').exists()
    with np.load(directory / 'initial_environment.npz') as initial:
        assert set(initial.files) == {'theta', 'cluster_ids'}
        assert initial['theta'].dtype == np.float64 and initial['theta'].shape == (n, d)
        assert np.isfinite(initial['theta']).all()
        assert initial['cluster_ids'].dtype == np.int32 and initial['cluster_ids'].shape == (n,)
    results = {r['policy_id']: r for r in json.loads((directory / 'results.json').read_text())}
    if meta['schema_version'] == 3:
        assert meta['regret_schedule'] == REGRET_SCHEDULE
        expected_times = regret_rounds(meta['horizon'], meta['snapshots_requested'])
        saved_times = np.load(directory / meta['regret_rounds_path'])
        assert saved_times.dtype == np.int64
        np.testing.assert_array_equal(saved_times, expected_times)
        assert meta['valid_sample_count'] == len(expected_times)
        expected_size = len(expected_times)
    else:
        expected_size = meta['horizon'] + 1
    total_values, snapshots, payload_bytes, disk_bytes = 0, 0, 0, 0
    for identity, policy in meta['policies'].items():
        _, array = load_regret_curve(directory, identity)
        assert array.dtype == np.float64 and array.shape == (expected_size,)
        assert array[0] == 0. and array[-1] == results[identity]['regret']
        previous = 0.
        for start in range(0, len(array), 1_000_000):
            block = array[start:start + 1_000_000]
            assert np.isfinite(block).all() and block[0] >= previous
            assert np.all(np.diff(block) >= 0.)
            previous = block[-1]
            total_values += len(block)
        kind = policy['spec']['kind']
        fields = {'theta'}
        if kind in ('ac', 'club', 'uniclub'):
            fields.add('graph_bits')
        if kind != 'ac':
            fields.add('cluster_ids')
        for t in meta['snapshots_completed']:
            path = directory / policy['snapshot_pattern'].format(round=t)
            with np.load(path) as state:
                assert set(state.files) == fields
                assert state['theta'].dtype == np.float64 and state['theta'].shape == (n, d)
                assert np.isfinite(state['theta']).all()
                if t == 0:
                    assert not state['theta'].any()
                if 'cluster_ids' in fields:
                    groups = state['cluster_ids']
                    assert groups.dtype == np.int32 and groups.shape == (n,)
                    assert np.all((groups >= 0) & (groups < n))
                if 'graph_bits' in fields:
                    adj = unpack_graph(state['graph_bits'], n)
                    np.testing.assert_array_equal(adj, adj.T)
                    np.testing.assert_array_equal(state['graph_bits'], np.packbits(adj.ravel(), bitorder='little'))
                    if 'cluster_ids' in fields:
                        assert np.all(~adj | (groups[:, None] == groups[None, :]))
                payload_bytes += sum(state[key].nbytes for key in state.files)
            disk_bytes += path.stat().st_size
            snapshots += 1
    return dict(status='passed', schema_version=meta['schema_version'], users=n, horizon=meta['horizon'],
                policies=len(meta['policies']), snapshot_files=snapshots,
                regret_values=total_values, regret_points_per_policy=expected_size,
                snapshot_payload_bytes=payload_bytes,
                snapshot_file_bytes=disk_bytes, curve_endpoints=0,
                seed_lineage=meta['seed_lineage'])


def audit_run(path):
    path = Path(path)
    return [dict(case=str(directory.relative_to(path)), **audit_case(directory))
            for directory in sorted(path.glob('alpha_*/seed_*'))]
