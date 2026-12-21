"""Grouped execution reproduces separate single-method task runs exactly."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'campaigns' / 'tasks' / 'main.json'
METHODS = ['LinUCB', 'Oracle', 'CLUB', 'SCLUB', 'LC-CLUB-L_C0.5']   # the collector compares LC-CLUB-L with all four
SEPARATE = ['LinUCB', 'SCLUB', 'LC-CLUB-L_C0.5']                      # also run alone (CLUB is slow early on)
IDS = [f'unit_sphere-zipf_0-seed10-{m}' for m in METHODS]
ROUNDS = '100000'   # the collectors read pair F1 from 1e5 rounds on


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True, capture_output=True)


def plan(max_hours=None):
    sys.path.insert(0, str(ROOT / 'campaigns'))
    from run_group import plan as make_plan
    return make_plan(TASKS, max_hours)


def test_plan_covers_every_task_once():
    tasks = {t['task_id']: t for t in json.loads(TASKS.read_text())['tasks']}
    for max_hours, groups in ((None, 75), (3, 225)):
        p = plan(max_hours)
        ids = [i for g in p['groups'] for i in g['task_ids']]
        assert sorted(ids) == sorted(tasks) and len(p['groups']) == groups
        assert len({g['group_id'] for g in p['groups']}) == len(p['groups'])
        if max_hours:
            assert all(g['estimated_hours'] <= max_hours or len(g['task_ids']) == 1 for g in p['groups'])
        for g in p['groups']:
            assert len({(tasks[i]['space'], tasks[i]['arrival'], tasks[i]['seed']) for i in g['task_ids']}) == 1


def test_group_views_match_separate_runs(tmp_path):
    tasks = {t['task_id']: t for t in json.loads(TASKS.read_text())['tasks']}
    run('campaigns/run_group.py', '--tasks', TASKS, '--results', tmp_path / 'grouped', '--ids', *IDS, '--rounds', ROUNDS)
    for i, method in zip(IDS, METHODS):
        view = tmp_path / 'grouped' / i
        assert json.loads((view / 'completion.json').read_text())['status'] == 'complete'
        assert all(a['status'] == 'passed' for a in json.loads((view / 'audit.json').read_text()))
        assert json.loads((view / 'manifest.json').read_text())['group']['policy_id'] == method
        assert (view / 'artifacts_sha256.json').exists()
        if method not in SEPARATE:
            continue
        single = tmp_path / 'single' / i
        run('campaigns/run_task.py', '--config', ROOT / tasks[i]['config'], '--out', single, '--rounds', ROUNDS)
        (case,) = view.glob('alpha_*/seed_*')
        other = single / case.relative_to(view)
        files = sorted(p.relative_to(other) for p in other.rglob('*') if p.is_file() and p.name != 'case.json')
        assert files == sorted(p.relative_to(case) for p in case.rglob('*') if p.is_file() and p.name != 'case.json')
        for relative in files:          # recording.json, results.json, regret arrays and every snapshot
            if relative.suffix == '.npz':
                with np.load(case / relative) as x, np.load(other / relative) as y:
                    assert x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files), relative
            else:
                assert (case / relative).read_bytes() == (other / relative).read_bytes(), relative
        rows = [json.loads((d / 'completion.json').read_text())['cases'][0] for d in (view, single)]
        for key in ('stream_sha256', 'paired_driver_sha256', 'counts_sha256', 'results'):
            assert rows[0][key] == rows[1][key], key
    subset = tmp_path / 'campaigns' / 'tasks' / 'subset.json'
    subset.parent.mkdir(parents=True)
    subset.write_text(json.dumps(dict(tasks=[tasks[i] for i in IDS])))
    evidence = tmp_path / 'evidence'
    run('analysis/collect_main.py', '--tasks', subset, '--results', tmp_path / 'grouped', '--out', evidence,
        '--policies', ','.join(METHODS))
    records = {r['policy']: r for r in json.loads((evidence / 'records.json').read_text())}
    with np.load(evidence / 'curves.npz') as curves:
        for i, method in zip(IDS, METHODS):
            if method in SEPARATE:
                (case,) = (tmp_path / 'single' / i).glob('alpha_*/seed_*')
                assert np.array_equal(curves[f'setting00__{method}'][0], np.load(case / 'regret' / f'{method}.npy'))
                assert records[method]['result'] == json.loads((case / 'results.json').read_text())[0]
