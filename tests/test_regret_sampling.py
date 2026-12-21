import json

import numpy as np
import pytest

from lcclub.environment import Source
from lcclub.policies import Policy, policy_specs
from tests.test_recording import recorded_config


def test_multiscale_grid_has_dense_linear_panels_and_all_snapshot_times():
    from lcclub.recording import regret_rounds, snapshot_rounds
    times = np.asarray(regret_rounds(100_000_000, snapshot_rounds(100_000_000)))
    assert len(times) == 3701 and times[0] == 0 and times[-1] == 100_000_000
    for lo, hi, step, count in [(0, 100_000, 100, 1000),
                               (100_000, 1_000_000, 1000, 900),
                               (1_000_000, 10_000_000, 10_000, 900),
                               (10_000_000, 100_000_000, 100_000, 900)]:
        segment = times[(times > lo) & (times <= hi)]
        np.testing.assert_array_equal(segment, np.arange(lo + step, hi + 1, step))
        assert len(segment) == count
    assert set(snapshot_rounds(100_000_000)) <= set(times)
    assert regret_rounds(137, [0, 40, 80, 120, 137]) == [0, 40, 80, 100, 120, 137]
    assert regret_rounds(1) == [0, 1]
    assert regret_rounds(101) == [0, 100, 101]
    with pytest.raises(ValueError):
        regret_rounds(1000, [1001])


def test_sampled_writer_matches_dense_replay_including_inside_batch_points(tmp_path):
    from lcclub import runner
    from lcclub.recording import load_regret, load_regret_curve
    cfg = recorded_config(rounds=1237, block=1000)
    cfg['recording'] = dict(schema_version=3, snapshot_rounds=[0, 1000, 1237])
    runner.run_case(cfg, 1.5, 10, tmp_path)
    case = tmp_path / 'alpha_1.5/seed_10'
    source = Source(cfg, 1.5, 10)
    expected_times = np.array([*range(0, 1201, 100), 1237])
    for spec in policy_specs(cfg, source):
        policy = Policy(spec, source)
        dense = np.zeros(cfg['rounds'] + 1)
        for start, batch in source.batches():
            trace = np.empty(len(batch[-1]))
            previous = policy.regret
            policy.step(batch, start, regret_trace=trace)
            dense[start + 1:start + len(trace) + 1] = previous + trace
        times, values = load_regret_curve(case, spec['policy_id'])
        np.testing.assert_array_equal(times, expected_times)
        np.testing.assert_array_equal(values, dense[expected_times])
        assert values[-1] == policy.regret
    
    with pytest.raises(ValueError, match='load_regret_curve'):
        load_regret(case, 'LinUCB')


def test_100m_files_have_only_sampled_capacity_and_unpublished_tail_is_hidden(tmp_path):
    from lcclub.recording import CaseRecorder, load_regret_curve
    cfg = recorded_config(rounds=100_000_000, block=1000)
    cfg['recording'] = dict(schema_version=3)
    source = Source(cfg, 1.5, 10, generate_users=False)
    policy = Policy(policy_specs(cfg, source)[0], source)
    CaseRecorder(tmp_path, cfg, source, [policy])
    meta = json.loads((tmp_path / 'recording.json').read_text())
    assert meta['regret_shape'] == [3701] and meta['valid_sample_count'] == 1
    assert len(list((tmp_path / 'regret').glob('*.npy'))) == 2
    assert all(path.stat().st_size < 30_000 for path in (tmp_path / 'regret').glob('*.npy'))
    times, values = load_regret_curve(tmp_path, 'LinUCB')
    np.testing.assert_array_equal(times, [0])
    np.testing.assert_array_equal(values, [0.])


def test_dense_curve_reader_has_round_labels_without_allocating_dense_time_array(tmp_path):
    from lcclub.recording import load_regret, load_regret_curve
    np.save(tmp_path / 'dense.npy', np.arange(10, dtype=np.float64))
    (tmp_path / 'recording.json').write_text(json.dumps(dict(schema_version=2,
        valid_through_round=3, policies={'test': {'regret_path': 'dense.npy'}})))
    times, values = load_regret_curve(tmp_path, 'test')
    assert isinstance(times, range) and list(times) == [0, 1, 2, 3]
    np.testing.assert_array_equal(values, load_regret(tmp_path, 'test'))
