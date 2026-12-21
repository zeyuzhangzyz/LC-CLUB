"""Run several tasks of a campaign that share a setting and seed in one process.

The task configurations must agree except for selected_policy_ids. All their methods then step
on the same generated batches, so the inputs are generated and hashed once per group instead of
once per method; regret curves, snapshots and results are bitwise identical to separate
run_task.py runs. The group runs in RESULTS/_groups/<group_id>; afterwards RESULTS/<task_id> is
written for every task with the single-method layout of run_task.py (arrays and snapshots are
hard links), so the collectors read it unchanged.

Usage:
  python campaigns/run_group.py --tasks campaigns/tasks/<campaign>.json --plan [--max-hours H] [--out PLAN]
  python campaigns/run_group.py --tasks campaigns/tasks/<campaign>.json --results RESULTS --ids ID [ID ...] [--rounds N]
"""
import argparse, hashlib, json, os, re, sys, tempfile
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[v] = '1'
os.environ['MPLBACKEND'] = 'Agg'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# CPU hours per 1e8 rounds on one core of the paper's cluster: policy time by method (LC and
# phase variants use the default) and the input generation, hashing and recording of a process.
HOURS = {'SCLUB': 1.55, 'UniCLUB': 1.0, 'CLUB': 0.35, 'LinUCB': 0.3, 'Oracle': 0.3, 'LinUCB-One': 0.3}
DEFAULT_HOURS = 0.7
INPUT_HOURS = 0.55


def method_hours(method, rounds=100_000_000):
    return HOURS.get(method, DEFAULT_HOURS) * rounds / 1e8


def load_tasks(path):
    """Task list with absolute config paths; configs are relative to the parent of campaigns/."""
    path = Path(path).resolve()
    tasks = json.loads(path.read_text())['tasks']
    for t in tasks:
        t['config_path'] = path.parents[2] / t['config']
    return tasks


def stream_key(config):
    return json.dumps({k: v for k, v in config.items() if k != 'selected_policy_ids'}, sort_keys=True)


def group_id(task_ids):
    prefix = os.path.commonprefix(task_ids)
    match = re.match(r'.*seed\d+-', prefix)        # the setting and seed part of the task IDs
    prefix = match.group(0) if match else prefix[:prefix.rfind('-') + 1]
    return prefix + 'group-' + hashlib.sha256('\n'.join(task_ids).encode()).hexdigest()[:8]


def plan(tasks_path, max_hours=None):
    """Group tasks whose configurations differ only in the method; split a group (first-fit
    decreasing) when its estimated hours would exceed max_hours."""
    tasks = load_tasks(tasks_path)
    order = {t['task_id']: i for i, t in enumerate(tasks)}
    by_key = {}
    for t in tasks:
        config = json.loads(t['config_path'].read_text())
        t['hours'] = method_hours(t['method'], config['rounds'])
        t['input_hours'] = INPUT_HOURS * config['rounds'] / 1e8
        by_key.setdefault(stream_key(config), []).append(t)
    groups = []
    for members in by_key.values():
        bins = []
        for t in sorted(members, key=lambda t: (-t['hours'], order[t['task_id']])):
            fit = next((b for b in bins if max_hours is None or b['hours'] + t['hours'] <= max_hours), None)
            if fit is None:
                fit = dict(hours=t['input_hours'], ids=[])
                bins.append(fit)
            fit['hours'] += t['hours']
            fit['ids'].append(t['task_id'])
        for b in bins:
            ids = sorted(b['ids'], key=order.get)
            groups.append(dict(group_id=group_id(ids), task_ids=ids, estimated_hours=round(b['hours'], 2)))
    path = Path(tasks_path).resolve()
    return dict(tasks=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                max_hours=max_hours, groups=groups,
                estimated_cpu_hours=round(sum(g['estimated_hours'] for g in groups), 1),
                separate_cpu_hours=round(sum(t['input_hours'] + t['hours'] for t in tasks), 1))


def select(case, index):
    """A case record restricted to the policy at position index; wall time is the group's."""
    return dict(case, results=[case['results'][index]], policy_seconds=[case['policy_seconds'][index]],
                group_policy_ids=[r['policy_id'] for r in case['results']])


def write_view(group_dir, view, task, group_info):
    from lcclub.audit_recording import audit_run
    from lcclub.recording import link_or_copy
    from lcclub.runner import sha, write_json
    policy = task['method']
    view.mkdir(exist_ok=False)
    manifest = json.loads((group_dir / 'manifest.json').read_text())
    manifest['group'] = dict(group_info, policy_id=policy, directory=os.path.relpath(group_dir, view),
                             task_config=task['config'], task_config_sha256=sha(task['config_path']))
    write_json(view / 'manifest.json', manifest)
    for path in sorted((group_dir / 'source_snapshot').rglob('*')):
        if path.is_file():
            dest = view / path.relative_to(group_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(path, dest)
    cases = {}
    for case_dir in sorted(group_dir.glob('alpha_*/seed_*')):
        target = view / case_dir.relative_to(group_dir)
        meta = json.loads((case_dir / 'recording.json').read_text())
        info = meta['policies'][policy]
        meta['policies'] = {policy: info}
        for relative in ['initial_environment.npz', meta['regret_rounds_path'], info['regret_path'],
                         *(info['snapshot_pattern'].format(round=t) for t in meta['snapshots_completed'])]:
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(case_dir / relative, target / relative)
        write_json(target / 'recording.json', meta)
        results = json.loads((case_dir / 'results.json').read_text())
        index = [r['policy_id'] for r in results].index(policy)
        write_json(target / 'results.json', [results[index]])
        case = json.loads((case_dir / 'case.json').read_text())
        cases[case['alpha'], case['seed']] = index
        write_json(target / 'case.json', select(case, index))
    completion = json.loads((group_dir / 'completion.json').read_text())
    completion['cases'] = [select(c, cases[c['alpha'], c['seed']]) for c in completion['cases']]
    completion['group'] = manifest['group']
    write_json(view / 'completion.json', completion)
    write_json(view / 'audit.json', audit_run(view))
    # Written last: its presence marks a complete task directory.
    artifacts = {str(p.relative_to(view)): sha(p) for p in sorted(view.rglob('*')) if p.is_file()}
    write_json(view / 'artifacts_sha256.json', artifacts)


def run_group(tasks_path, task_ids, results, rounds=None, gid=None):
    tasks = {t['task_id']: t for t in load_tasks(tasks_path)}
    members = [tasks[i] for i in task_ids]
    configs = [json.loads(t['config_path'].read_text()) for t in members]
    if len({stream_key(c) for c in configs}) != 1:
        raise SystemExit('tasks of a group must agree in every setting except selected_policy_ids')
    if any(c.get('selected_policy_ids') != [t['method']] for c, t in zip(configs, members)):
        raise SystemExit('each task configuration must select exactly its own method')
    config = dict(configs[0], selected_policy_ids=[t['method'] for t in members])
    if rounds:
        config['rounds'] = rounds
    gid = gid or group_id(task_ids)
    out = results / '_groups' / gid
    views = [results / t['task_id'] for t in members]
    if out.exists() or any(v.exists() for v in views):
        raise SystemExit('output exists; choose a new results directory')
    from lcclub.runner import run
    from lcclub.audit_recording import audit_run
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='lcclub-') as tmp:
        eff = Path(tmp) / 'config.json'
        eff.write_text(json.dumps(config, indent=2) + '\n')
        run(eff, out, 'paper')
    audits = audit_run(out)
    if not audits:
        raise RuntimeError('no completed recorded case')
    (out / 'audit.json').write_text(json.dumps(audits, indent=2) + '\n')
    info = dict(group_id=gid, task_ids=list(task_ids), rounds=config['rounds'])
    for task, view in zip(members, views):
        write_view(out, view, task, info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--plan', action='store_true', help='print a grouping of all tasks and exit')
    p.add_argument('--max-hours', type=float, help='with --plan: split groups above this estimate')
    p.add_argument('--out', type=Path, help='with --plan: write the plan to this file')
    p.add_argument('--results', type=Path)
    p.add_argument('--ids', nargs='+')
    p.add_argument('--group', help='group ID (default: derived from the task IDs)')
    p.add_argument('--rounds', type=int, help='override the horizon, e.g. for a quick check')
    a = p.parse_args()
    if a.plan:
        text = json.dumps(plan(a.tasks, a.max_hours), indent=2) + '\n'
        if a.out:
            a.out.write_text(text)
        else:
            print(text, end='')
        return
    if not a.results or not a.ids:
        p.error('--results and --ids are required to run a group')
    run_group(a.tasks, a.ids, a.results.resolve(), a.rounds, a.group)


if __name__ == '__main__':
    main()
