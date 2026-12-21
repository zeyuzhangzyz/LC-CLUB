import json

import numpy as np
import pytest

from lcclub.environment import Source
from lcclub.policies import Policy, policy_specs
from tests.test_unit_sphere import unit_sphere_config


def recorded_config(**updates):
    cfg = unit_sphere_config(rounds=137, block=40, users=20, workers=1, seeds=[10], alphas=[1.5])
    cfg['recording'] = dict(schema_version=3, snapshot_schedule='multiscale_10k_to_100m',
                            snapshot_rounds=[0, 40, 80, 120, 137])
    cfg.update(updates)
    return cfg


@pytest.mark.parametrize('space', ['unit_sphere', 'constructed_h2a4b4', 'augmented_unit_sphere'])
@pytest.mark.parametrize('method', ['LinUCB', 'Oracle', 'CLUB', 'SCLUB', 'UniCLUB',
                                  'LC-CLUB-U', 'LC-CLUB-L'])
def test_recording_preserves_actions_state_and_every_regret_prefix(space, method):
    cfg = recorded_config(arm_space=space, reward_model='gaussian' if space == 'unit_sphere' else 'bernoulli')
    source = Source(cfg, 1.5, 10)
    spec = next(s for s in policy_specs(cfg, source) if s['method'] == method)
    
    if spec['kind'] == 'ac':
        spec = dict(method=method, kind='ac', q=3, prefix_policy=int(method.endswith('-L')),
                    gamma=source.gamma)
    observed, control = Policy(spec, source), Policy(spec, source)
    total = 0.
    for start, batch in source.batches():
        local = np.full(len(batch[-1]), np.nan)
        actions = observed.step(batch, start, trace=True, regret_trace=local)
        expected_actions = control.step(batch, start, trace=True)
        np.testing.assert_array_equal(actions, expected_actions)
        losses = batch[1].max(axis=1) - batch[1][np.arange(len(actions)), actions]
        np.testing.assert_array_equal(local, np.cumsum(losses))
        total += local[-1]
        assert observed.regret == control.regret == total
        for key in control.state:
            np.testing.assert_array_equal(observed.state[key], control.state[key])
    if spec['kind'] == 'ac':
        assert observed.state['admitted'].any()


def test_snapshot_schedule_matches_requested_multiscale_rounds():
    from lcclub.recording import snapshot_rounds
    expected_w = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20,
                  25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 200, 300,
                  400, 500, 600, 700, 800, 900, 1000, 1200, 1400, 1600,
                  1800, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000,
                  7000, 8000, 9000, 10000]
    assert snapshot_rounds(100_000_000) == [t * 10000 for t in expected_w]
    assert snapshot_rounds(25_001) == [0, 10_000, 20_000, 25_001]
    assert snapshot_rounds(1) == [0, 1]


@pytest.mark.parametrize('updates', [dict(block=3000), dict(rounds=0),
    dict(recording={'schema_version': 9}),
    dict(recording={'schema_version': 3, 'snapshot_rounds': [0, 2, 2]}),
    dict(recording={'schema_version': 3, 'snapshot_rounds': [0, 1.5]}),
    dict(recording={'schema_version': 3, 'snapshot_rounds': [0, 40, 200]})])
def test_invalid_snapshot_schedule_fails_before_running(updates):
    from lcclub.recording import recording_schedule
    with pytest.raises(ValueError):
        recording_schedule(recorded_config(**updates))


def test_partial_regret_file_advertises_only_a_durable_valid_prefix(tmp_path):
    from lcclub.recording import CaseRecorder, load_regret_curve
    cfg = recorded_config()
    source = Source(cfg, 1.5, 10)
    policy = Policy(policy_specs(cfg, source)[0], source)
    recorder = CaseRecorder(tmp_path, cfg, source, [policy])
    for start, batch in source.batches():
        trace = np.empty(len(batch[-1]))
        previous = policy.regret
        policy.step(batch, start, regret_trace=trace)
        recorder.record_batch(policy, start, previous + trace)
        if start == 0:
            recorder.checkpoint(40, [policy])
            saved_regret, saved_theta = policy.regret, policy.state['hats'].copy()
        else:
            break
    metadata = json.loads((tmp_path / 'recording.json').read_text())
    assert metadata['status'] == 'running'
    assert metadata['valid_through_round'] == 40
    assert metadata['snapshots_completed'] == [0, 40]
    series = np.load(tmp_path / metadata['policies']['LinUCB']['regret_path'], mmap_mode='r')
    assert series.shape == (6,) and series[0] == 0.
    assert series[1] == saved_regret
    times, values = load_regret_curve(tmp_path, 'LinUCB')
    np.testing.assert_array_equal(times, [0, 40])
    np.testing.assert_array_equal(values, [0., saved_regret])
    with np.load(tmp_path / 'snapshots/LinUCB/t000000040.npz') as snapshot:
        np.testing.assert_array_equal(snapshot['theta'], saved_theta)


def test_runner_recording_is_passive_and_snapshots_match_independent_execution(tmp_path):
    from lcclub import runner
    from lcclub.recording import load_regret_curve, unpack_graph
    cfg = recorded_config()
    old_cfg = {k: v for k, v in cfg.items() if k != 'recording'}
    old = runner.run_case(old_cfg, 1.5, 10, tmp_path / 'old')
    new = runner.run_case(cfg, 1.5, 10, tmp_path / 'new')
    assert old['results'] == new['results']
    assert old['stream_sha256'] == new['stream_sha256']
    directory = tmp_path / 'new/alpha_1.5/seed_10'
    metadata = json.loads((directory / 'recording.json').read_text())
    assert metadata['status'] == 'complete' and metadata['valid_through_round'] == 137
    source = Source(cfg, 1.5, 10)
    for spec in policy_specs(cfg, source):
        policy = Policy(spec, source)
        times, series = load_regret_curve(directory, spec['policy_id'])
        for start, batch in source.batches():
            policy.step(batch, start)
            t = start + len(batch[-1])
            with np.load(directory / f"snapshots/{spec['policy_id']}/t{t:09d}.npz") as snapshot:
                np.testing.assert_array_equal(snapshot['theta'], policy.state['hats'])
                index = np.searchsorted(times, t)
                assert times[index] == t and series[index] == policy.regret
                if 'adj' in policy.state:
                    np.testing.assert_array_equal(unpack_graph(snapshot['graph_bits'], source.n), policy.state['adj'])
                if 'groups' in policy.state:
                    np.testing.assert_array_equal(snapshot['cluster_ids'], policy.state['groups'])
        assert np.all(np.diff(series) >= 0.)
    with np.load(directory / 'initial_environment.npz') as initial:
        np.testing.assert_array_equal(initial['theta'], source.theta)
        np.testing.assert_array_equal(initial['cluster_ids'], source.labels)
    from lcclub.audit_recording import audit_case
    report = audit_case(directory)
    assert report['snapshot_files'] == 35 and report['regret_values'] == 7 * 6
    corrupted = np.load(directory / 'regret/LinUCB.npy', mmap_mode='r+')
    corrupted[1] = -1.
    corrupted.flush()
    with pytest.raises(AssertionError):
        audit_case(directory)


def test_group_merging_preserves_complete_recordings_without_duplicate_storage(tmp_path):
    from lcclub import runner
    cfg = recorded_config()
    cfg['policy_groups'] = [['SCLUB'], ['LC-CLUB-U_C0.5', 'LC-CLUB-L_C0.5'],
                            ['CLUB', 'UniCLUB', 'LinUCB', 'Oracle']]
    specs = policy_specs(cfg, Source(cfg, 1.5, 10))
    serial = tmp_path / 'serial'
    grouped = tmp_path / 'grouped'
    runner.run_case(cfg, 1.5, 10, serial)
    pieces = [runner.run_case(cfg, 1.5, 10, grouped, policy_ids=ids, algorithm_group=i)
              for i, ids in enumerate(cfg['policy_groups'])]
    runner.merge_group_cases(cfg, grouped, pieces, specs)
    expected = serial / 'alpha_1.5/seed_10'
    actual = grouped / 'alpha_1.5/seed_10'
    left = json.loads((expected / 'recording.json').read_text())
    right = json.loads((actual / 'recording.json').read_text())
    assert left == right
    for path in expected.rglob('*.npy'):
        dest = actual / path.relative_to(expected)
        np.testing.assert_array_equal(np.load(path), np.load(dest))
    for path in (expected / 'snapshots').rglob('*.npz'):
        with np.load(path) as a, np.load(actual / path.relative_to(expected)) as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    piece_file = grouped / '_algorithm_groups/group_00/alpha_1.5/seed_10/regret/SCLUB.npy'
    assert piece_file.stat().st_ino == (actual / 'regret/SCLUB.npy').stat().st_ino


def test_prepare_source_has_no_horizon_sized_arrivals_but_same_truth_and_probabilities():
    cfg = recorded_config()
    prepared = Source(dict(cfg, rounds=100_000_000), 1.5, 10, generate_users=False)
    actual = Source(cfg, 1.5, 10)
    assert prepared.users is None
    np.testing.assert_array_equal(prepared.theta, actual.theta)
    np.testing.assert_array_equal(prepared.probabilities, actual.probabilities)
    lineage = prepared.seed_lineage()
    np.testing.assert_array_equal(actual.users, np.random.default_rng(
        np.random.SeedSequence(**lineage['arrivals_sample_seed'])).choice(actual.n, size=cfg['rounds'], p=actual.probabilities))
    with pytest.raises(RuntimeError, match='without generating'):
        next(prepared.batches())


def test_reader_rejects_future_tail_and_incomplete_checkpoint_cannot_be_final(tmp_path):
    from lcclub.recording import CaseRecorder, load_regret_curve
    cfg = recorded_config()
    source = Source(cfg, 1.5, 10)
    policy = Policy(policy_specs(cfg, source)[0], source)
    recorder = CaseRecorder(tmp_path, cfg, source, [policy])
    times, values = load_regret_curve(tmp_path, 'LinUCB')
    assert times.tolist() == [0] and values.tolist() == [0.]
    with pytest.raises(ValueError, match='unfinished'):
        recorder.finish([policy])
    with pytest.raises(ValueError, match='different rounds'):
        recorder.checkpoint(40, [policy])


