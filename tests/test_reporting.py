import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from reproduce import main, summarize

POLICIES = ['LinUCB', 'Oracle', 'CLUB', 'SCLUB', 'UniCLUB', 'LC-CLUB-U_C0.5', 'LC-CLUB-L_C0.5']


def make_run(root, policies=POLICIES):
    root.mkdir(parents=True, exist_ok=True)
    config = dict(arm_space='unit_sphere', rounds=3_000_000, seeds=[10, 11], alphas=[1.5],
                  selected_policy_ids=policies)
    manifest = dict(config=config, effective_policies=[dict(policy_id=p) for p in policies])
    (root / 'manifest.json').write_text(json.dumps(manifest))
    completion = dict(status='complete', cases=[dict(alpha=1.5, seed=s) for s in config['seeds']])
    (root / 'completion.json').write_text(json.dumps(completion))
    for seed, values in [(10, [0., 1., 6.]), (11, [0., 3., 12.])]:
        case = root / 'alpha_1.5' / f'seed_{seed}'
        case.mkdir(parents=True)
        np.save(case / 'rounds.npy', np.array([0, 2_000_000, 3_000_000], dtype=np.int64))
        np.save(case / 'values.npy', np.array(values))
        metadata = dict(schema_version=3, status='complete', valid_through_round=3_000_000,
                        valid_sample_count=3, regret_shape=[3], regret_rounds_path='rounds.npy',
                        policies={policy: dict(regret_path='values.npy') for policy in policies})
        (case / 'recording.json').write_text(json.dumps(metadata))
        (case / 'results.json').write_text(json.dumps([
            dict(policy_id=policy, regret=values[-1]) for policy in policies]))
    return completion


def test_report_subtracts_within_seed_and_rejects_missing_case(tmp_path):
    completion = make_run(tmp_path)
    rows, summaries, plots = summarize(tmp_path)
    assert len(rows) == 14 and len(summaries) == 7 and len(plots) == 1
    for row in summaries:
        assert row['final_regret_mean'] == 9.
        assert row['final_regret_se'] == pytest.approx(3.)
        assert row['last_1m_increment_mean'] == 7.
        assert row['last_1m_increment_se'] == pytest.approx(2.)
    completion['cases'].pop()
    (tmp_path / 'completion.json').write_text(json.dumps(completion))
    with pytest.raises(ValueError, match='incomplete case matrix'):
        summarize(tmp_path)


@pytest.mark.parametrize('policies', [['LinUCB'], ['LC-CLUB-L_C0.6'],
                                     ['LC-CLUB-L_C0.5', 'LC-CLUB-L_C0.6'], ['Oracle']])
def test_report_cli_accepts_method_subsets_and_coefficients(tmp_path, monkeypatch, policies):
    runs, out = tmp_path / 'runs', tmp_path / 'report'
    make_run(runs, policies)
    monkeypatch.setattr(sys, 'argv', ['reproduce.py', '--runs', str(runs), '--out', str(out)])
    main()
    with (out / 'summary.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r['policy_id'] for r in rows] == policies
    assert len(list(out.glob('*.png'))) == int(policies != ['Oracle'])
    provenance = json.loads((out / 'report_manifest.json').read_text())
    assert provenance['source_sha256']['reproduce.py'] == hashlib.sha256(
        (Path(__file__).resolve().parents[1] / 'reproduce.py').read_bytes()).hexdigest()
    assert provenance['inputs_sha256']['manifest.json'] == hashlib.sha256(
        (runs / 'manifest.json').read_bytes()).hexdigest()


def test_report_rejects_missing_method_in_one_seed(tmp_path):
    make_run(tmp_path)
    path = tmp_path / 'alpha_1.5/seed_11/recording.json'
    meta = json.loads(path.read_text())
    meta['policies'].pop('CLUB')
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='policy'):
        summarize(tmp_path)


def test_report_rejects_duplicate_case(tmp_path):
    completion = make_run(tmp_path)
    completion['cases'].append(completion['cases'][0])
    (tmp_path / 'completion.json').write_text(json.dumps(completion))
    with pytest.raises(ValueError, match='case matrix'):
        summarize(tmp_path)
