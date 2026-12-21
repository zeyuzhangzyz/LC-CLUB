import json
import os
from pathlib import Path
import tempfile

import numpy as np

SCHEDULE = 'multiscale_10k_to_100m'
REGRET_SCHEDULE = 'multiscale_100k_to_100m'
REGRET_BANDS = ((100_000, 100), (1_000_000, 1000),
                (10_000_000, 10_000), (100_000_000, 100_000))


def snapshot_rounds(horizon):
    if type(horizon) is not int or not 1 <= horizon <= 100_000_000:
        raise ValueError('recording horizon must be an integer in [1, 100M]')
    small = [*range(1, 11), *range(12, 21, 2), *range(25, 51, 5), *range(60, 101, 10)]
    requested = [t * 10_000 for t in small] + [t * 1_000_000 for t in small]
    return sorted({0, horizon, *(t for t in requested if t <= horizon)})


def regret_rounds(horizon, required_rounds=()):
    
    snapshot_rounds(horizon)  
    required = list(required_rounds)
    if any(type(t) is not int or not 0 <= t <= horizon for t in required):
        raise ValueError('required regret rounds must be integers within the horizon')
    times = {0, horizon, *required}
    lower = 0
    for upper, step in REGRET_BANDS:
        times.update(range(lower + step, min(horizon, upper) + 1, step))
        lower = upper
    return sorted(times)


def recording_schedule(config):
    if 'recording' not in config:
        return None
    options = config['recording']
    if not isinstance(options, dict) or options.get('schema_version') != 3:
        raise ValueError('recording requires sampled schema_version=3')
    if options.get('snapshot_schedule', SCHEDULE) != SCHEDULE:
        raise ValueError('unknown snapshot schedule')
    if options.get('regret_schedule', REGRET_SCHEDULE) != REGRET_SCHEDULE:
        raise ValueError('unknown regret schedule')
    if set(options) - {'schema_version', 'snapshot_schedule', 'snapshot_rounds', 'regret_schedule'}:
        raise ValueError('unknown recording options')
    horizon, block = config['rounds'], config['block']
    times = snapshot_rounds(horizon)
    if type(block) is not int or block <= 0:
        raise ValueError('block must be a positive integer')
    if 'snapshot_rounds' in options:
        supplied = options['snapshot_rounds']
        if (not isinstance(supplied, list) or not supplied
                or any(type(t) is not int or not 0 <= t <= horizon for t in supplied)
                or supplied != sorted(set(supplied))):
            raise ValueError('snapshot_rounds must be unique sorted integers within the horizon')
        times = sorted({0, horizon, *supplied})
    if any(t % block for t in times if t != horizon):
        raise ValueError('snapshot rounds must align with the existing block boundaries')
    return times


def atomic_write(path, writer):
    
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, lambda handle: handle.write((json.dumps(value, indent=2, allow_nan=False) + '\n').encode()))


def atomic_npz(path, **arrays):
    atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays))


def policy_identity(policy):
    return policy.spec.get('policy_id', f"{policy.spec['method']}_q{policy.spec['q']}")


def load_regret(case_dir, identity):
    
    times, values = load_regret_curve(case_dir, identity)
    if not isinstance(times, range):
        raise ValueError('sample indices are not rounds; use load_regret_curve for schema 3')
    return values


def load_regret_curve(case_dir, identity):
    
    directory = Path(case_dir)
    metadata = json.loads((directory / 'recording.json').read_text())
    array = np.load(directory / metadata['policies'][identity]['regret_path'], mmap_mode='r')
    if metadata['schema_version'] in (1, 2):
        size = metadata['valid_through_round'] + 1
        return range(size), array[:size]
    if metadata['schema_version'] != 3:
        raise ValueError('unknown recording schema')
    times = np.load(directory / metadata['regret_rounds_path'], mmap_mode='r')
    if (times.dtype != np.int64 or times.shape != array.shape
            or list(times.shape) != metadata['regret_shape']):
        raise ValueError('regret time axis and values have incompatible shapes or dtype')
    size = int(np.searchsorted(times, metadata['valid_through_round'], side='right'))
    if size != metadata['valid_sample_count']:
        raise ValueError('inconsistent published regret prefix')
    return times[:size], array[:size]


def unpack_graph(packed, users):
    
    packed = np.asarray(packed)
    if (type(users) is not int or users < 1 or packed.dtype != np.uint8
            or packed.shape != ((users * users + 7) // 8,)):
        raise ValueError('invalid packed adjacency dimensions or dtype')
    return np.unpackbits(packed, count=users * users, bitorder='little').reshape(users, users).astype(bool)


def snapshot_state(policy, t):
    
    st = policy.state
    result = dict(theta=np.asarray(st['hats'], dtype=np.float64))
    if 'adj' in st:
        result['graph_bits'] = np.packbits(st['adj'].ravel(), bitorder='little')
    if 'groups' in st:
        if np.any(st['groups'] < 0) or np.any(st['groups'] > np.iinfo(np.int32).max):
            raise ValueError('cluster IDs cannot be represented as nonnegative int32')
        result['cluster_ids'] = st['groups'].astype(np.int32)
    return result


class CaseRecorder:
    def __init__(self, case_dir, config, source, policies):
        self.directory = Path(case_dir)
        self.times = recording_schedule(config)
        if self.times is None:
            raise ValueError('recording is not enabled')
        self.horizon = config['rounds']
        self.regret_times = np.asarray(regret_rounds(self.horizon, self.times), dtype=np.int64)
        self.arrays, self.written = {}, {}
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / 'regret').mkdir(exist_ok=False)
        self.metadata = dict(schema_version=3, status='running',
            valid_through_round=0, valid_sample_count=1,
            snapshots_requested=self.times, snapshots_completed=[],
            horizon=self.horizon, users=source.n, d=source.d, seed=source.seed, alpha=source.alpha,
            regret_definition='sum(max_a x[t,a]^T theta[user[t]] - x[t,chosen]^T theta[user[t]])',
            regret_dtype='float64', regret_shape=[len(self.regret_times)],
            regret_schedule=REGRET_SCHEDULE, regret_rounds_path='regret/rounds.npy',
            regret_rounds_dtype='int64', regret_bands=[list(band) for band in REGRET_BANDS],
            regret_index='value j is after regret/rounds.npy[j] rounds; index 0 is zero',
            regret_validity='read only valid_sample_count samples whose round <= valid_through_round',
            regret_sampling='exact cumulative values; all snapshot rounds and final round included; no smoothing',
            summation='within-block cumulative sum plus preceding block total',
            snapshot_timing='after private update, graph/set update and certification at round t',
            snapshot_fields=dict(theta='float64 [users,d], personal ridge estimate hats',
                                 graph_bits='uint8 packed native adjacency; C-order n*n, little bit order',
                                 cluster_ids='int32 [users], native group IDs; omitted for LC policies'),
            restart_support='compact analysis snapshots only; no sufficient statistics or resume support',
            seed_lineage=source.seed_lineage(), policies={})
        self.metadata['arrival'] = source.arrival_metadata()
        self.metadata['arm_space'] = source.arm_space
        self.metadata['reward_model'] = source.reward_model
        atomic_write(self.directory / self.metadata['regret_rounds_path'],
                     lambda handle: np.save(handle, self.regret_times, allow_pickle=False))
        atomic_npz(self.directory / 'initial_environment.npz', theta=source.theta,
                   cluster_ids=source.labels.astype(np.int32))
        for policy in policies:
            identity = policy_identity(policy)
            if identity in self.arrays or Path(identity).name != identity:
                raise ValueError('policy identities must be unique safe filenames')
            relative = f'regret/{identity}.npy'
            self.arrays[identity] = np.lib.format.open_memmap(
                self.directory / relative, mode='w+', dtype=np.float64, shape=self.regret_times.shape)
            self.arrays[identity][0] = 0.
            self.written[identity] = 0
            (self.directory / 'snapshots' / identity).mkdir(parents=True, exist_ok=False)
            self.metadata['policies'][identity] = dict(regret_path=relative,
                snapshot_pattern=f'snapshots/{identity}/t{{round:09d}}.npz', spec=policy.spec)
        self.checkpoint(0, policies)

    def record_batch(self, policy, start, cumulative):
        identity = policy_identity(policy)
        end = start + len(cumulative)
        if (self.metadata['status'] != 'running' or start != self.written[identity]
                or not start < end <= self.horizon or cumulative[-1] != policy.regret):
            raise ValueError('noncontiguous or inconsistent cumulative regret batch')
        left, right = np.searchsorted(self.regret_times, [start, end], side='right')
        self.arrays[identity][left:right] = cumulative[self.regret_times[left:right] - start - 1]
        self.written[identity] = end

    def checkpoint(self, t, policies):
        if t not in self.times or t in self.metadata['snapshots_completed']:
            raise ValueError('unexpected or duplicate snapshot round')
        expected_index = len(self.metadata['snapshots_completed'])
        if self.times[expected_index] != t:
            raise ValueError('cannot skip a requested snapshot')
        if {policy_identity(p) for p in policies} != set(self.arrays):
            raise ValueError('checkpoint must include every policy in the case')
        for policy in policies:
            identity = policy_identity(policy)
            if self.written[identity] != t or int(policy.state['counts'].sum()) != t:
                raise ValueError('snapshot and regret prefix are at different rounds')
            self.arrays[identity].flush()
            path = self.directory / 'snapshots' / identity / f't{t:09d}.npz'
            atomic_npz(path, **snapshot_state(policy, t))
        self.metadata['snapshots_completed'].append(t)
        self.metadata['valid_through_round'] = t
        self.metadata['valid_sample_count'] = int(np.searchsorted(self.regret_times, t, side='right'))
        atomic_json(self.directory / 'recording.json', self.metadata)

    def finish(self, policies):
        if (self.metadata['valid_through_round'] != self.horizon
                or self.metadata['snapshots_completed'] != self.times):
            raise ValueError('cannot complete an unfinished recording')
        for policy in policies:
            identity = policy_identity(policy)
            if self.arrays[identity][-1] != policy.regret:
                raise ValueError('final regret disagrees with recorded sequence')
        self.metadata['status'] = 'complete'
        atomic_json(self.directory / 'recording.json', self.metadata)


def link_or_copy(source, target):
    
    import shutil
    try:
        os.link(source, target)
    except OSError:
        if Path(target).exists():
            raise
        shutil.copyfile(source, target)


def merge_recordings(directories, target):
    records = [json.loads((d / 'recording.json').read_text()) for d in directories]
    first = records[0]
    for record in records:
        if record['status'] != 'complete' or any(record[k] != first[k] for k in first if k != 'policies'):
            raise ValueError('incomplete or incompatible algorithm-group recordings')
    merged = dict(first, policies={})
    if first['schema_version'] == 3:
        relative = first['regret_rounds_path']
        expected_times = np.load(directories[0] / relative)
        for directory in directories[1:]:
            np.testing.assert_array_equal(np.load(directory / relative), expected_times)
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(directories[0] / relative, target / relative)
    with np.load(directories[0] / 'initial_environment.npz') as expected:
        for directory, record in zip(directories, records):
            with np.load(directory / 'initial_environment.npz') as actual:
                if actual.files != expected.files:
                    raise ValueError('initial environment fields differ')
                for key in expected.files:
                    np.testing.assert_array_equal(actual[key], expected[key])
            for identity, details in record['policies'].items():
                if identity in merged['policies']:
                    raise ValueError('duplicate policy recording')
                merged['policies'][identity] = details
                paths = [details['regret_path']] + [details['snapshot_pattern'].format(round=t)
                                                   for t in first['snapshots_requested']]
                for relative in paths:
                    dest = target / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    link_or_copy(directory / relative, dest)
    link_or_copy(directories[0] / 'initial_environment.npz', target / 'initial_environment.npz')
    atomic_json(target / 'recording.json', merged)
