"""Run the groups of a plan (written by run_group.py --plan) with a fixed number of workers.

Groups whose task directories are complete, for the current task configurations and horizon,
are skipped, so a stopped queue can be started again. A group with partial or mismatching output
is reported and left for inspection, never overwritten, and the queue then exits nonzero.
--launcher prefixes every group command, e.g. inside a Slurm allocation
"srun --exclusive --nodes=1 --ntasks=1 --cpus-per-task=1 --cpu-bind=cores".

Usage: python campaigns/run_queue.py --plan PLAN --results RESULTS --workers N [--tasks TASKS] [--rounds N] [--launcher CMD]
(--tasks: the plan's task list at another location, e.g. after copying a campaign to a cluster)
"""
import argparse, hashlib, json, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def state(group, results, configs, rounds):
    """complete, partial or pending; complete only if every task directory was written from the
    current configuration of its task and with the requested horizon."""
    def done(task_id):
        path = results / task_id / 'artifacts_sha256.json'
        if not path.exists():
            return False
        manifest = json.loads((results / task_id / 'manifest.json').read_text())
        config = configs[task_id]
        return (manifest.get('group', {}).get('task_config_sha256') == hashlib.sha256(config.read_bytes()).hexdigest()
                and manifest['config']['rounds'] == (rounds or json.loads(config.read_text())['rounds']))
    if all(done(t) for t in group['task_ids']):
        return 'complete'
    if (results / '_groups' / group['group_id']).exists() or any((results / t).exists() for t in group['task_ids']):
        return 'partial'
    return 'pending'


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--tasks', type=Path, help="the plan's task list, if it has moved")
    p.add_argument('--rounds', type=int, help='override the horizon, e.g. for a preflight')
    p.add_argument('--launcher', default='', help='command prefix for every group, e.g. srun ...')
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    results = a.results.resolve()
    logs = results / '_logs'
    logs.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.resolve() if a.tasks else ROOT / plan['tasks']
    configs = {t['task_id']: tasks.parents[2] / t['config'] for t in json.loads(tasks.read_text())['tasks']}
    groups = sorted(plan['groups'], key=lambda g: (-g['estimated_hours'], g['group_id']))
    states = {g['group_id']: state(g, results, configs, a.rounds) for g in groups}
    pending = [g for g in groups if states[g['group_id']] == 'pending']
    queue = dict(plan=str(a.plan.resolve()), started_unix=time.time(), rounds=a.rounds,
                 complete=[k for k, v in states.items() if v == 'complete'],
                 partial=[k for k, v in states.items() if v == 'partial'],
                 pending=len(pending), finished=[], failed=[])
    status = logs / f'queue-{int(time.time())}.json'
    write(status, queue)
    print(json.dumps(dict(complete=len(queue['complete']), partial=queue['partial'], pending=len(pending))),
          flush=True)

    def run(group):
        gid = group['group_id']
        cmd = [*shlex.split(a.launcher), sys.executable, str(ROOT / 'campaigns' / 'run_group.py'),
               '--tasks', str(tasks), '--results', str(results), '--group', gid, '--ids', *group['task_ids']]
        if a.rounds:
            cmd += ['--rounds', str(a.rounds)]
        tick = time.perf_counter()
        with (logs / f'{gid}.{int(time.time())}.log').open('x') as handle:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        return dict(group=gid, returncode=proc.returncode, wall_seconds=time.perf_counter() - tick,
                    complete=state(group, results, configs, a.rounds) == 'complete')

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(run, g) for g in pending]):
            item = future.result()
            queue['finished' if item['returncode'] == 0 and item['complete'] else 'failed'].append(item)
            write(status, queue)
            print(json.dumps(item), flush=True)
    queue['finished_unix'] = time.time()
    write(status, queue)
    return 1 if queue['failed'] or queue['partial'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
