import math
from copy import deepcopy
from functools import lru_cache
from threading import Lock

import numpy as np

from lcclub.baselines.readable.environment import two_level_zipf_probabilities
from .randomness import RNG_PROTOCOL, stream_seed


MODELS = ('zipf', 'sine', 'balanced_shuffle', 'user_blocks',
          'cluster_blocks_random_users', 'cluster_user_blocks',
          'permuted_cluster_user_blocks', 'staggered_entry', 'churn', 'zipf_shift')
# Nonstationary oblivious models; each agent has a seeded rank r_i (a permutation).
#   staggered_entry: agent of rank r joins at round 1 + floor(r * entry_fraction * T / u);
#                    each round draws uniformly among the agents that have joined.
#   churn:           agent of rank r is active during [s_r, s_r + W), W = window_fraction * T,
#                    s_r = floor(r (T - W) / (u - 1)); each round draws uniformly among active agents.
#   zipf_shift:      two-level Zipf(alpha) frequencies whose ranks are redrawn every epoch_rounds.
NONSTATIONARY_PARAMETERS = dict(staggered_entry={'entry_fraction'}, churn={'window_fraction'},
                                zipf_shift={'epoch_rounds'})
EQUAL_USER_COUNTS = ('balanced_shuffle', 'user_blocks', 'cluster_user_blocks',
                     'permuted_cluster_user_blocks')
SINE_CHUNK = 65_536
SINE_PERIOD = 10_000_000
_SINE_CACHE_LOCK = Lock()
MATRIX_ALIASES = {}
MATRIX_MODELS = MODELS


@lru_cache(maxsize=1)
def _make_sine_cycle(period):
    values = np.arange(period, dtype=np.float64)
    values *= 2 * np.pi / period
    np.sin(values, out=values)
    values.flags.writeable = False
    return values


def sine_cycle_table(period):
    
    if type(period) is not int or period < 2:
        raise ValueError('sine period must be an integer of at least two rounds')
    with _SINE_CACHE_LOCK:
        return _make_sine_cycle(period)


def selected_arrivals(values=None):
    
    values = ['zipf'] if values is None else list(values)
    if not values or any(v not in (*MODELS, 'all') for v in values):
        raise ValueError('unknown or empty arrival selection')
    if 'all' in values:
        if len(values) != 1:
            raise ValueError('select all arrivals by itself, without additional models')
        return list(MATRIX_MODELS)
    return list(dict.fromkeys(MATRIX_ALIASES.get(model, model) for model in values))


def with_arrival(config, model):
    result = deepcopy(config)
    if model == 'zipf':
        result.pop('arrival', None)
    else:
        result['arrival'] = dict(model=model)
        if model == 'sine':
            result['arrival'].update(amplitude=1., period_rounds=SINE_PERIOD)
    return result


class ArrivalSchedule:
    def __init__(self, labels, length, alpha, seed, settings=None):
        labels = np.asarray(labels)
        if (labels.ndim != 1 or not len(labels)
                or not np.issubdtype(labels.dtype, np.integer)):
            raise ValueError('arrival labels must be a nonempty integer vector')
        if type(length) is not int or length < 1:
            raise ValueError('arrival horizon must be a positive integer')
        settings = {'model': 'zipf'} if settings is None else settings
        if not isinstance(settings, dict) or settings.get('model') not in MODELS:
            raise ValueError(f'unknown arrival model: {settings!r}')
        self.model = settings['model']
        allowed = {'model'} | ({'amplitude', 'phase_step', 'time_scale', 'period_rounds'}
                               if self.model == 'sine' else NONSTATIONARY_PARAMETERS.get(self.model, set()))
        if settings.keys() - allowed:
            raise ValueError(f'unknown arrival parameters: {sorted(settings.keys() - allowed)}')
        self.labels, self.length, self.alpha = labels, length, alpha
        self.n, self.seed = len(labels), seed
        self.sample_seed = stream_seed(seed, 'arrival_sample')
        self.order_seed = stream_seed(seed, 'arrival_order')
        self.clusters = np.unique(labels)
        self.members = [np.flatnonzero(labels == c) for c in self.clusters]
        if self.model in EQUAL_USER_COUNTS and length % self.n:
            raise ValueError('equal-count arrival horizon must be divisible by the number of users')
        if self.model == 'cluster_blocks_random_users' and length % len(self.clusters):
            raise ValueError('cluster-block arrival horizon must be divisible by the number of clusters')
        self.probabilities = None
        self.user_order, self.cluster_order = None, None
        self.period_rounds = None
        if self.model == 'zipf':
            self.probabilities = two_level_zipf_probabilities(labels, alpha, self.order_seed)
        elif self.model == 'sine':
            self.amplitude = settings.get('amplitude', 1.)
            if (not isinstance(self.amplitude, (int, float))
                    or not math.isfinite(self.amplitude) or not 0 <= self.amplitude <= 1):
                raise ValueError('invalid sine amplitude')
            if 'period_rounds' in settings:
                self.period_rounds = settings['period_rounds']
                if ('phase_step' in settings or 'time_scale' in settings
                        or type(self.period_rounds) is not int or self.period_rounds < 2
                        or self.n < 2 or self.period_rounds % self.n):
                    raise ValueError('balanced sine requires an integer period divisible by users >= 2; '
                                     'do not mix period_rounds with phase_step/time_scale')
                self.phase_ranks = np.random.default_rng(self.order_seed).permutation(self.n)
                self.phase_offsets = self.phase_ranks * (self.period_rounds // self.n)
            else:
                
                self.phase_step = settings.get('phase_step', .2)
                self.time_scale = settings.get('time_scale', 30.)
                if (not all(isinstance(v, (int, float)) and math.isfinite(v) for v in
                            (self.phase_step, self.time_scale))
                        or self.phase_step <= 0 or self.time_scale <= 0):
                    raise ValueError('invalid sine phase_step or time_scale')
                phases = (np.arange(self.n) + 1) * self.phase_step
                if self.amplitude == 1 and abs(np.exp(1j * phases).mean()) >= 1 - 1e-12:
                    raise ValueError('amplitude-one sine requires distinct user phases')
        elif self.model == 'user_blocks':
            self.user_order = np.random.default_rng(self.order_seed).permutation(self.n)
        elif self.model in ('staggered_entry', 'churn'):
            self.user_order = np.random.default_rng(self.order_seed).permutation(self.n)
            if self.model == 'staggered_entry':
                self.entry_fraction = settings.get('entry_fraction', .5)
                if not 0 < self.entry_fraction <= 1:
                    raise ValueError('entry_fraction must lie in (0, 1]')
                self.starts = (np.arange(self.n) * self.entry_fraction * length / self.n).astype(np.int64)
                self.window = length
            else:
                self.window_fraction = settings.get('window_fraction', .2)
                if not 0 < self.window_fraction < 1 or self.n < 2:
                    raise ValueError('window_fraction must lie in (0, 1) and u >= 2')
                self.window = int(round(self.window_fraction * length))
                self.starts = (np.arange(self.n) * (length - self.window) // (self.n - 1)).astype(np.int64)
                if self.starts[1] >= self.window:
                    raise ValueError('churn windows must overlap so that every round has an active agent')
        elif self.model == 'zipf_shift':
            self.epoch_rounds = settings.get('epoch_rounds', 10_000_000)
            if type(self.epoch_rounds) is not int or self.epoch_rounds < 1:
                raise ValueError('epoch_rounds must be a positive integer')
            epochs = -(-length // self.epoch_rounds)
            self.epoch_seeds = self.order_seed.spawn(epochs)
            self.epoch_probabilities = np.stack([
                two_level_zipf_probabilities(labels, alpha, s) for s in self.epoch_seeds])
        elif self.model == 'cluster_user_blocks':
            self.cluster_order = self.clusters
            rng = np.random.default_rng(self.order_seed)
            self.user_order = np.concatenate([rng.permutation(members) for members in self.members])
        elif self.model == 'permuted_cluster_user_blocks':
            rng = np.random.default_rng(self.order_seed)
            order = rng.permutation(len(self.clusters))
            self.cluster_order = self.clusters[order]
            self.user_order = np.concatenate([rng.permutation(self.members[c]) for c in order])

    def metadata(self):
        record = dict(model=self.model, horizon=self.length, users=self.n,
                      generated_before_learning=True, depends_on_rewards_or_actions=False,
                      generator=('ordered_blocks' if self.model in
                                         ('user_blocks', 'cluster_user_blocks') else 'arrival_schedule'),
                      rng='numpy.default_rng/PCG64', rng_protocol=RNG_PROTOCOL)
        if self.model == 'zipf':
            record.update(arrival_type='iid_stochastic', alpha=self.alpha,
                          rank_seed=self.order_seed.state, sample_seed=self.sample_seed.state,
                          construction='two_level_zipf_random_ranks')
        elif self.model == 'sine':
            record.update(arrival_type='nonstationary_stochastic', sample_seed=self.sample_seed.state,
                          amplitude=self.amplitude, round_index_origin=1, sampler_chunk=SINE_CHUNK)
            if self.period_rounds is not None:
                record.update(generator='balanced_phase_sine', period_rounds=self.period_rounds,
                              phase_seed=self.order_seed.state, phase_ranks=self.phase_ranks.tolist(),
                              phase_layout='seeded_uniform_permutation', phase_rank_origin=0,
                              formula='p_i(t)=(1+A*sin(2*pi*(t/P+r_i/u)))/u', normalizer=self.n,
                              sampler='cached_cycle_rejection', cycle_cache_entries=self.period_rounds,
                              cycle_cache_bytes=self.period_rounds * 8,
                              cycle_cache_scope='one_readonly_table_per_process_shared_by_threads',
                              repeats_arrival_draws=False)
            else:
                record.update(phase_step=self.phase_step, time_scale=self.time_scale, user_index_origin=1,
                              formula='p_i(t)=(1+A*sin(i*phase_step+t/time_scale))/sum_j(1+A*sin(j*phase_step+t/time_scale))',
                              sampler='uniform_proposal_rejection')
        elif self.model == 'balanced_shuffle':
            record.update(arrival_type='random_permutation_fixed_counts',
                          sample_seed=self.sample_seed.state, visits_per_user=self.length // self.n)
        elif self.model in ('staggered_entry', 'churn'):
            record.update(arrival_type='nonstationary_oblivious', sample_seed=self.sample_seed.state,
                          order_seed=self.order_seed.state, user_order=self.user_order.tolist(),
                          start_rounds_zero_based=self.starts.tolist(), window_rounds=self.window,
                          within_active='uniform_with_replacement')
            if self.model == 'staggered_entry':
                record['entry_fraction'] = self.entry_fraction
            else:
                record['window_fraction'] = self.window_fraction
        elif self.model == 'zipf_shift':
            record.update(arrival_type='nonstationary_oblivious', alpha=self.alpha,
                          sample_seed=self.sample_seed.state, epoch_rounds=self.epoch_rounds,
                          epoch_order_seeds=[x.state for x in self.epoch_seeds],
                          construction='two_level_zipf_random_ranks_redrawn_each_epoch')
        elif self.model == 'cluster_blocks_random_users':
            record.update(arrival_type='nonstationary_stochastic', sample_seed=self.sample_seed.state,
                          cluster_order=self.clusters.tolist(),
                          rounds_per_cluster=self.length // len(self.clusters),
                          within_cluster='uniform_with_replacement')
        else:
            record.update(arrival_type='randomized_oblivious_blocks',
                          user_order=self.user_order.tolist(), visits_per_user=self.length // self.n)
            if self.cluster_order is not None:
                record['cluster_order'] = self.cluster_order.tolist()
            record['order_seed'] = self.order_seed.state
        return record

    def generate(self):
        rng = np.random.default_rng(self.sample_seed)
        if self.model == 'zipf':
            return rng.choice(self.n, size=self.length, p=self.probabilities)
        if self.model == 'sine':
            return self._sine(rng)
        if self.model in ('staggered_entry', 'churn'):
            return self._active_ranges(rng)
        if self.model == 'zipf_shift':
            users = np.empty(self.length, dtype=np.int64)
            for e, start in enumerate(range(0, self.length, self.epoch_rounds)):
                stop = min(start + self.epoch_rounds, self.length)
                users[start:stop] = rng.choice(self.n, size=stop - start, p=self.epoch_probabilities[e])
            return users
        if self.model == 'balanced_shuffle':
            users = np.repeat(np.arange(self.n, dtype=np.int64), self.length // self.n)
            rng.shuffle(users)
            return users
        if self.model == 'cluster_blocks_random_users':
            users = np.empty(self.length, dtype=np.int64)
            size = self.length // len(self.clusters)
            for c, members in enumerate(self.members):
                for start in range(c * size, (c + 1) * size, SINE_CHUNK):
                    stop = min(start + SINE_CHUNK, (c + 1) * size)
                    users[start:stop] = members[rng.integers(len(members), size=stop - start)]
            return users
        return np.repeat(self.user_order.astype(np.int64), self.length // self.n)

    def _active_ranges(self, rng):
        # Active ranks at zero-based round t form the contiguous range [lo(t), hi(t)].
        users = np.empty(self.length, dtype=np.int64)
        for start in range(0, self.length, SINE_CHUNK):
            t = np.arange(start, min(start + SINE_CHUNK, self.length), dtype=np.int64)
            hi = np.searchsorted(self.starts, t, side='right') - 1
            lo = np.searchsorted(self.starts, t - self.window, side='right')
            if (hi < lo).any():
                raise RuntimeError('a round without active agents')
            ranks = lo + (rng.random(len(t)) * (hi - lo + 1)).astype(np.int64)
            users[start:start + len(t)] = self.user_order[np.minimum(ranks, hi)]
        return users

    def _sine(self, rng):
        if self.period_rounds is not None:
            return self._sine_cached(rng)
        users = np.empty(self.length, dtype=np.int64)
        for start in range(0, self.length, SINE_CHUNK):
            
            
            pending = np.arange(SINE_CHUNK)
            chunk = np.empty(SINE_CHUNK, dtype=np.int64)
            while len(pending):
                candidates = rng.integers(self.n, size=len(pending))
                weights = 1 + self.amplitude * np.sin(
                    (candidates + 1) * self.phase_step + (start + pending + 1) / self.time_scale)
                accepted = rng.random(len(pending)) * (1 + self.amplitude) < weights
                chunk[pending[accepted]] = candidates[accepted]
                pending = pending[~accepted]
            stop = min(start + SINE_CHUNK, self.length)
            users[start:stop] = chunk[:stop - start]
        return users

    def _sine_cached(self, rng):
        
        
        table = sine_cycle_table(self.period_rounds)
        factored = self.period_rounds % 4 == 0
        if factored:
            
            
            phase_sin = table[self.phase_offsets]
            phase_cos = table[(self.phase_offsets + self.period_rounds // 4) % self.period_rounds]
        users = np.empty(self.length, dtype=np.int64)
        for start in range(0, self.length, SINE_CHUNK):
            pending = np.arange(SINE_CHUNK)
            times = (start + pending + 1) % self.period_rounds
            if factored:
                time_sin = table[times]
                time_cos = table[(times + self.period_rounds // 4) % self.period_rounds]
            chunk = np.empty(SINE_CHUNK, dtype=np.int64)
            while len(pending):
                candidates = rng.integers(self.n, size=len(pending))
                if factored:
                    values = (time_sin[pending] * phase_cos[candidates]
                              + time_cos[pending] * phase_sin[candidates])
                else:
                    indices = (times[pending] + self.phase_offsets[candidates]) % self.period_rounds
                    values = table[indices]
                weights = 1 + self.amplitude * values
                accepted = rng.random(len(pending)) * (1 + self.amplitude) < weights
                chunk[pending[accepted]] = candidates[accepted]
                pending = pending[~accepted]
            stop = min(start + SINE_CHUNK, self.length)
            users[start:stop] = chunk[:stop - start]
        return users
