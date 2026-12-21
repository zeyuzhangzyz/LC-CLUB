import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from .environment import Source, context_envelope
from .baselines.readable.environment import problem as bounded_problem
from .randomness import RNG_PROTOCOL
from .policies import Policy, policy_specs
from .recording import CaseRecorder, recording_schedule, merge_recordings, link_or_copy

MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parent
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS')


def write_json(path, value):
    path = Path(path)
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def write_csv(path, rows):
    with Path(path).open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def code_files():
    return sorted([*MODULE.rglob('*.py'), *ROOT.glob('*.py'), *ROOT.glob('tests/*.py'),
                   *ROOT.glob('configs/*.json'), *ROOT.glob('*.md'),
                   ROOT / 'requirements.txt', ROOT / 'VERSION.json'])


def prepare_output(out, config, mode, execution=None):
    recording_schedule(config)
    prepared_source = Source(config, config['alphas'][0], config['seeds'][0], generate_users=False)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in code_files()}
    for relative in hashes:
        dest = out / 'source_snapshot' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dest)
    manifest = dict(mode=mode, status='started', started_utc=datetime.now(timezone.utc).isoformat(),
                    config=config, rng_protocol=RNG_PROTOCOL, source_sha256=hashes,
                    source_reference=json.loads((ROOT / 'VERSION.json').read_text()),
                    command=list(getattr(sys, 'orig_argv', [sys.executable, *sys.argv])),
                    launcher='python run.py',
                    platform=platform.platform(), machine=platform.machine(), python=sys.version,
                    packages={x: importlib.metadata.version(x) for x in
                              ('numpy', 'numba', 'scipy', 'scikit-learn', 'matplotlib', 'pytest', 'threadpoolctl')},
                    resources=dict(workers=config['workers'], numerical_threads=1, gpu=False,
                                   environment={k: os.environ.get(k) for k in THREAD_ENV}),
                    certification_counting=dict(LC_CLUB_U='n_i >= q',
                                                LC_CLUB_L='n_i / ln(K) >= q',
                                                log_base='natural', K=config['arms']),
                    interpretation='empirical simulation with recorded configuration, source hashes and dependency versions',
                    pairing='one arrival/context/linear-mean/feedback-draw/random-arm batch shared by every method',
                    feedback=(dict(model='bernoulli', formula='y=1{U<x^T theta}, U~Uniform(0,1)',
                                   clipped=False, certification_noise_bound=.5)
                              if config.get('reward_model') == 'bernoulli' else
                              dict(model='gaussian', formula='y=x^T theta+epsilon',
                                   standard_deviation=config['reward_sd'], clipped=False)),
                    config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
    manifest['arrival'] = prepared_source.arrival_metadata()
    manifest['theta_protocol'] = prepared_source.theta_protocol
    if execution is not None:
        manifest['resources'].update(execution)
    if 'certification' in config:
        manifest['certification_counting'].update(
            LC_CLUB_U='rho_C(n_i) < gamma/4', LC_CLUB_L='rho_C(n_i / ln(K)) < gamma/4',
            formula='C R sqrt((d/lambda_proxy)(1+ln(1+s))/(1+s)) + ridge S/(ridge+s lambda_proxy)',
            check_frequency='after every own observation; exact precomputed first crossing',
            q_field='derived uniform first crossing retained only as a compatibility field')
        manifest['effective_policies'] = policy_specs(config, prepared_source)
    write_json(out / 'manifest.json', manifest)
    return out, manifest


def check_threads():
    if any(os.environ.get(k) != '1' for k in THREAD_ENV):
        raise RuntimeError('use run.py to set one numerical thread')
    info = threadpool_info()
    if any(x['num_threads'] > 1 for x in info):
        raise RuntimeError(f'multithreaded numerical library: {info}')
    return info


def warmup(config):
    small = dict(config, rounds=12, users=10, block=12, q_grid=[2])
    small.pop('certification', None)
    small.pop('selected_policy_ids', None)
    if small.pop('preference_centers', None) is not None:
        # The JIT warmup uses the default construction, so it needs its gap.
        small['gap'] = bounded_problem(n_users=small['users'], n_clusters=small['clusters'])[2]
    small.pop('arrival', None)
    source = Source(small, 0., 999)
    start, batch = next(source.batches())
    for array in batch:
        array.flags.writeable = False
    for spec in policy_specs(small, source):
        Policy(spec, source, [1, 2]).step(batch, start)
        if 'recording' in config:
            Policy(spec, source).step(batch, start, regret_trace=np.empty(len(batch[-1])))


def resolve_policy_groups(config, specs):
    groups = config.get('policy_groups')
    if groups is None:
        return None
    expected = [s['policy_id'] for s in specs]
    if not isinstance(groups, list) or not groups or any(
            not isinstance(g, list) or not g or any(not isinstance(x, str) for x in g)
            for g in groups):
        raise ValueError('policy_groups must partition all policy IDs exactly once')
    flat = [identity for group in groups for identity in group]
    if len(flat) != len(set(flat)) or set(flat) != set(expected):
        raise ValueError('policy_groups must partition all policy IDs exactly once')
    return groups


def case_directory(out, alpha, seed, algorithm_group=None):
    root = Path(out)
    if algorithm_group is not None:
        root = root / '_algorithm_groups' / f'group_{algorithm_group:02d}'
    return root / f'alpha_{alpha:g}' / f'seed_{seed}'


def timed_task(function, *args, **kwargs):
    
    wall, cpu = time.perf_counter(), time.thread_time()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - wall, time.thread_time() - cpu


def prepare_batch(batches, stream_hash, paired_driver_hash):
    tick = time.perf_counter()
    item = next(batches, None)
    generation_seconds = time.perf_counter() - tick
    if item is None:
        return None, generation_seconds, 0.
    tick = time.perf_counter()
    for array in item[1]:
        
        array.flags.writeable = False
        stream_hash.update(memoryview(array))
    for array in item[1][2:]:
        paired_driver_hash.update(memoryview(array))
    return item, generation_seconds, time.perf_counter() - tick


def step_policy(policy, batch, start, recorded):
    trace = np.empty(len(batch[-1])) if recorded else None
    previous_regret = policy.regret
    policy.step(batch, start, regret_trace=trace)
    return previous_regret + trace if recorded else None


def run_case(config, alpha, seed, out, feasibility=False, policy_ids=None,
             algorithm_group=None):
    begun, cpu = time.perf_counter(), time.process_time()
    started_unix = time.time()
    check_threads()
    times = recording_schedule(config)
    if feasibility and times is not None:
        raise ValueError('state recording requires a policy experiment, not feasibility mode')
    with threadpool_limits(limits=1):
        source = Source(config, alpha, seed)
        specs = policy_specs(config, source)
        if policy_ids is not None:
            if feasibility or not policy_ids or len(policy_ids) != len(set(policy_ids)):
                raise ValueError('invalid algorithm group')
            selected = {s.get('policy_id'): s for s in specs}
            if not set(policy_ids) <= selected.keys():
                raise ValueError('unknown policy ID in algorithm group')
            specs = [s for s in specs if s.get('policy_id') in policy_ids]
        if feasibility:
            
            
            
            diagnostic_q = math.ceil((config['rounds'] + 1) / min(1., math.log(source.k)))
            specs = [dict(method=name, kind='ac', q=diagnostic_q,
                          prefix_policy=prefix, gamma=source.gamma, admission_mode=0, pooling_mode=1)
                     for prefix, name in enumerate(('Uniform', 'LinUCB'))]
        policies = [Policy(s, source, config['q_grid'] if feasibility else ()) for s in specs]
        case_dir = case_directory(out, alpha, seed, algorithm_group)
        case_dir.mkdir(parents=True, exist_ok=False)
        tick = time.perf_counter()
        recorder = CaseRecorder(case_dir, config, source, policies) if times is not None else None
        recording_seconds = time.perf_counter() - tick if recorder else 0.
        requested_times = set(times or [])
        policy_seconds = np.zeros(len(policies))
        generation_seconds = 0.
        hashing_seconds = 0.
        trajectory = []
        stream_hash = hashlib.sha256()
        paired_driver_hash = hashlib.sha256()
        batches = source.batches()
        while True:
            item, generated, hashed = prepare_batch(batches, stream_hash, paired_driver_hash)
            generation_seconds += generated
            hashing_seconds += hashed
            if item is None:
                break
            start, batch = item
            for i, policy in enumerate(policies):
                curve, elapsed, _ = timed_task(step_policy, policy, batch, start, recorder is not None)
                policy_seconds[i] += elapsed
                if recorder:
                    tick = time.perf_counter()
                    recorder.record_batch(policy, start, curve)
                    recording_seconds += time.perf_counter() - tick
                if not feasibility and recorder is None:
                    row = dict(t=start + len(batch[-1]), method=policy.spec['method'],
                               q=policy.spec['q'], regret=policy.regret,
                               pre_cert_regret=float(policy.pre_regret.sum()) if policy.spec['kind'] == 'ac' else None)
                    if 'policy_id' in policy.spec:
                        row.update(policy_id=policy.spec['policy_id'],
                                   coefficient=policy.spec.get('radius_parameters', {}).get('coefficient'))
                    trajectory.append(row)
            end = start + len(batch[-1])
            if recorder and end in requested_times:
                tick = time.perf_counter()
                recorder.checkpoint(end, policies)
                recording_seconds += time.perf_counter() - tick
            if (start + len(batch[-1])) % 1000000 == 0:
                print(f"progress space={config.get('arm_space', 'smoothed_sphere')} seed={seed} "
                      f"group={algorithm_group if algorithm_group is not None else 'all'} "
                      f"rounds={start + len(batch[-1])}/{config['rounds']} "
                      f"wall={time.perf_counter() - begun:.1f}s", flush=True)
        counts = np.bincount(source.users, minlength=source.n)
        if recorder is None:
            extra_environment = ({'probabilities': source.probabilities}
                                 if source.probabilities is not None else {})
            np.savez_compressed(case_dir / 'environment.npz', users=source.users, counts=counts,
                                theta=source.theta, labels=source.labels, **extra_environment)
        if feasibility:
            rows = []
            for policy in policies:
                for j, q in enumerate(config['q_grid']):
                    reached = counts >= q
                    for user in np.flatnonzero(reached):
                        rows.append(dict(alpha=alpha, seed=seed, method=policy.spec['method'], q=q,
                                         user=int(user), error=float(np.linalg.norm(
                                             policy.snapshot_hats[user, j] - source.theta[user])),
                                         lambda_min=float(policy.snapshot_eigen[user, j])))
                np.savez_compressed(case_dir / (policy.spec['method'] + '.npz'), **policy.saved_state())
            write_csv(case_dir / 'personal_errors.csv', rows)
            results = []
        else:
            results = []
            for policy in policies:
                record = policy.metrics()
                record.update(alpha=alpha, seed=seed)
                results.append(record)
                if recorder is None:
                    state_name = policy.spec.get('policy_id', f"{policy.spec['method']}_q{policy.spec['q']}")
                    np.savez_compressed(case_dir / f'{state_name}.npz', **policy.saved_state())
            write_json(case_dir / 'results.json', results)
            if recorder is None:
                write_csv(case_dir / 'trajectory.csv', trajectory)
        if recorder:
            recorder.finish(policies)
        record = dict(alpha=alpha, seed=seed, stream_sha256=stream_hash.hexdigest(),
                      arrival=source.arrival_metadata(),
                      paired_driver_sha256=paired_driver_hash.hexdigest(),
                      wall_seconds=time.perf_counter() - begun, cpu_seconds=time.process_time() - cpu,
                      generation_seconds=generation_seconds,
                      hashing_seconds=hashing_seconds,
                      recording_seconds=recording_seconds,
                      policy_seconds=[dict(method=s['method'], q=s['q'], seconds=float(v)) for s, v in zip(specs, policy_seconds)],
                      worker_pid=os.getpid(), threadpools=threadpool_info(), results=results)
        if recorder is None:
            record['counts'] = counts.tolist()
        else:
            record['counts_sha256'] = hashlib.sha256(counts.tobytes()).hexdigest()
        if algorithm_group is not None:
            record.update(algorithm_group=algorithm_group, policy_ids=policy_ids,
                          started_unix=started_unix, finished_unix=time.time())
        write_json(case_dir / 'case.json', record)
        return record


def merge_group_cases(config, out, pieces, specs):
    groups = resolve_policy_groups(config, specs)
    order = {s['policy_id']: i for i, s in enumerate(specs)}
    expected = {(a, s, g) for a in config['alphas'] for s in config['seeds']
                for g in range(len(groups))}
    actual = {(p['alpha'], p['seed'], p['algorithm_group']) for p in pieces}
    if actual != expected or len(pieces) != len(expected):
        raise ValueError('incomplete algorithm-group results')
    merged = []
    compact = 'recording' in config
    count_key = 'counts_sha256' if compact else 'counts'
    for alpha in config['alphas']:
        for seed in config['seeds']:
            group_cases = sorted([p for p in pieces if (p['alpha'], p['seed']) == (alpha, seed)],
                                 key=lambda p: p['algorithm_group'])
            first = group_cases[0]
            for piece in group_cases:
                if any(piece[key] != first[key] for key in
                       ('stream_sha256', 'paired_driver_sha256', count_key, 'arrival')):
                    raise ValueError('algorithm-group random stream mismatch')
            rows = [r for p in group_cases for r in p['results']]
            if len(rows) != len(specs) or {r['policy_id'] for r in rows} != set(order):
                raise ValueError('incomplete or duplicate policy results')
            rows.sort(key=lambda r: order[r['policy_id']])
            directories = [case_directory(out, alpha, seed, p['algorithm_group']) for p in group_cases]
            target = case_directory(out, alpha, seed)
            target.mkdir(parents=True, exist_ok=False)
            if compact:
                merge_recordings(directories, target)
            else:
                with np.load(directories[0] / 'environment.npz') as reference:
                    for directory in directories[1:]:
                        with np.load(directory / 'environment.npz') as other:
                            if reference.files != other.files:
                                raise ValueError('algorithm-group environment mismatch')
                            for key in reference.files:
                                np.testing.assert_array_equal(reference[key], other[key])
                link_or_copy(directories[0] / 'environment.npz', target / 'environment.npz')
                trajectory = []
                for directory, piece in zip(directories, group_cases):
                    with (directory / 'trajectory.csv').open(newline='') as handle:
                        trajectory.extend(csv.DictReader(handle))
                    for row in piece['results']:
                        name = row['policy_id'] + '.npz'
                        link_or_copy(directory / name, target / name)
                trajectory.sort(key=lambda r: (int(r['t']), order[r['policy_id']]))
                write_csv(target / 'trajectory.csv', trajectory)
            write_json(target / 'results.json', rows)
            timing_order = {(s['method'], s['q']): order[s['policy_id']] for s in specs}
            timings = [t for p in group_cases for t in p['policy_seconds']]
            timings.sort(key=lambda t: timing_order[t['method'], t['q']])
            record = dict(alpha=alpha, seed=seed, stream_sha256=first['stream_sha256'],
                          arrival=first['arrival'],
                          paired_driver_sha256=first['paired_driver_sha256'],
                          wall_seconds=max(p['finished_unix'] for p in group_cases)
                                       - min(p['started_unix'] for p in group_cases),
                          cpu_seconds=sum(p['cpu_seconds'] for p in group_cases),
                          generation_seconds=sum(p['generation_seconds'] for p in group_cases),
                          hashing_seconds=sum(p.get('hashing_seconds', 0.) for p in group_cases),
                          recording_seconds=sum(p.get('recording_seconds', 0.) for p in group_cases),
                          policy_seconds=timings, worker_pids=[p['worker_pid'] for p in group_cases],
                          threadpools=[t for p in group_cases for t in p['threadpools']], results=rows,
                          algorithm_group_records=[str((d / 'case.json').relative_to(out)) for d in directories])
            record[count_key] = first[count_key]
            write_json(target / 'case.json', record)
            merged.append(record)
    return merged


def run(config_path, out, mode):
    config = json.loads(Path(config_path).read_text())
    config.setdefault('rng_protocol', RNG_PROTOCOL)
    if 'execution_backend' in config:
        raise ValueError('execution_backend is unsupported; use workers=1..4 for local CPU processes')
    if 'certification' in config and mode == 'feasibility':
        raise ValueError('the raw-q feasibility diagnostic requires a q_grid config')
    if not 1 <= config['workers'] <= 4:
        raise ValueError('at most four CPU workers')
    if 'policy_groups' in config and (mode == 'feasibility' or 'certification' not in config):
        raise ValueError('algorithm groups require an empirical experiment')
    check_threads()
    out, manifest = prepare_output(out, config, mode)
    groups = resolve_policy_groups(config, manifest.get('effective_policies', []))
    started = time.perf_counter()
    tick = time.perf_counter()
    warmup(config)
    warm_seconds = time.perf_counter() - tick
    print(f'warmup/cache preparation {warm_seconds:.2f}s', flush=True)
    cases = []
    case_tick = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
        if groups is None:
            futures = [pool.submit(run_case, config, alpha, seed, str(out), mode == 'feasibility')
                       for alpha in config['alphas'] for seed in config['seeds']]
        else:
            futures = [pool.submit(run_case, config, alpha, seed, str(out), False, identities, index)
                       for alpha in config['alphas'] for seed in config['seeds']
                       for index, identities in enumerate(groups)]
        for f in as_completed(futures):
            case = f.result()
            cases.append(case)
            print(f"completed {len(cases)}/{len(futures)} alpha={case['alpha']} seed={case['seed']} "
                  f"group={case.get('algorithm_group', 'all')} "
                  f"wall={case['wall_seconds']:.2f}s", flush=True)
    case_seconds = time.perf_counter() - case_tick
    return finish_output(out, config, manifest, cases, started, case_seconds, warm_seconds)


def finish_output(out, config, manifest, cases, started, case_seconds, warm_seconds):
    
    groups = resolve_policy_groups(config, manifest.get('effective_policies', []))
    if groups is not None:
        cases = merge_group_cases(config, out, cases, manifest['effective_policies'])
    current = {key: sha(ROOT / key) for key in manifest['source_sha256']}
    if current != manifest['source_sha256']:
        raise RuntimeError('source changed during run; snapshot preserved but completion refused')
    summary = dict(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
                   warmup_seconds=warm_seconds, case_execution_wall_seconds=case_seconds,
                   total_wall_seconds=time.perf_counter() - started,
                   total_worker_cpu_seconds=sum(c['cpu_seconds'] for c in cases),
                   cases=sorted(cases, key=lambda c: (c['alpha'], c['seed'])),
                   source_hashes_unchanged=True)
    write_json(out / 'completion.json', summary)
    artifacts, cached_hashes = {}, {}
    for path in out.rglob('*'):
        if path.is_file():
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if identity not in cached_hashes:
                cached_hashes[identity] = sha(path)
            artifacts[str(path.relative_to(out))] = cached_hashes[identity]
    write_json(out / 'artifacts_sha256.json', artifacts)
    print(json.dumps({k: v for k, v in summary.items() if k != 'cases'}), flush=True)
    return out
