import math
import json
import numpy as np
from lcclub.baselines.kernels import ac_online as ac
from lcclub.baselines.kernels import club_experiment as club
from lcclub.baselines.kernels import sclub_experiment as sc
from .kernels import ac_loop, ac_loop_global, ac_loop_phase
from .environment import context_envelope
from .certification import empirical_schedule
from .shared_pools import POOL_CACHE_MODE
from . import sclub_fast
from lcclub.baselines.readable.uniclub import theoretical_exploration_rounds


def certification_schedule(q, prefix_policy, arms):
    
    if prefix_policy == 1:
        if arms < 2:
            raise ValueError('LinUCB certification counting requires K >= 2')
        scale, rule = math.log(arms), 'linucb_inverse_log_k'
    else:
        scale, rule = 1., 'uniform_unit'
    
    return dict(certification_rule=rule, certification_increment=1. / scale,
                admission_own_count=math.ceil(q * scale))


def policy_specs(config, source):
    specs = _all_policy_specs(config, source)
    if 'selected_policy_ids' not in config:
        return specs
    selected = config['selected_policy_ids']
    if (not isinstance(selected, list) or not selected
            or any(not isinstance(p, str) for p in selected)
            or len(set(selected)) != len(selected)
            or not set(selected) <= {s.get('policy_id') for s in specs}):
        raise ValueError('selected_policy_ids must be a nonempty unique subset of empirical policy IDs')
    return [s for s in specs if s.get('policy_id') in selected]


def _all_policy_specs(config, source):
    specs = [dict(method='LinUCB', kind='ref', variant=2, q=0),
             dict(method='Oracle', kind='ref', variant=3, q=0),
             dict(method='CLUB', kind='club', q=0),
             dict(method='SCLUB', kind='ref', variant=0, q=0, merge_scan=sclub_fast.MODE)]
    if config.get('global_model'):
        # LinUCB-One: one model shared by all agents (fixed single group).
        specs.append(dict(method='LinUCB-One', kind='ref', variant=4, q=0))
    if config.get('club_test_unseen'):
        # CLUB-unseen: the deletion test also covers neighbours without observations.
        specs.append(dict(method='CLUB-unseen', kind='club', q=0, test_unseen=1))
    if 'certification' in config:
        calibration = config['certification']
        if 'q_grid' in config:
            raise ValueError('empirical-radius configs must not impose a q_grid')
        if calibration['rule'] != 'empirical_count_radius' or calibration['ridge'] != 1.:
            raise ValueError('unsupported empirical rule or ridge; the kernels use ridge=1')
        if len(set(calibration['coefficients'])) != len(calibration['coefficients']):
            raise ValueError('duplicate empirical coefficients')
        for spec in specs:
            spec['policy_id'] = spec['method']
        native = dict(lambda_x=source.lambda_x, delta=.05, L=context_envelope(config))
        # Gap input of the LC policies: the true minimum gap times gap_multiplier (default 1).
        multiplier = float(calibration.get('gap_multiplier', 1.))
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError('gap_multiplier must be finite and positive')
        gap_input = source.gamma * multiplier
        suffix = '' if multiplier == 1. else f'_g{multiplier:g}'
        specs.append(dict(method='UniCLUB', policy_id='UniCLUB', kind='uniclub', q=0,
                          exploration_rule='uniclub_theoretical_T0',
                          exploration_rounds=theoretical_exploration_rounds(
                              source.n, source.d, gamma=source.gamma, **native), **native))
        for coefficient in calibration['coefficients']:
            parameters = dict(coefficient=coefficient,
                              noise_bound=.5 if source.reward_mode else config['reward_sd'],
                              d=source.d, lambda_proxy=calibration['moment_factor'] * source.lambda_x,
                              ridge=calibration['ridge'], norm_bound=calibration['norm_bound'])
            uniform = empirical_schedule(parameters, 0, source.k, gap_input)
            for prefix, method in enumerate(['LC-CLUB-U', 'LC-CLUB-L']):
                specs.append(dict(method=method, policy_id=f'{method}_C{coefficient:g}{suffix}',
                                  kind='ac', q=uniform['admission_own_count'], shared_pool_mode=POOL_CACHE_MODE,
                                  q_source='derived_uniform_radius_crossing', prefix_policy=prefix,
                                  admission_mode=0, pooling_mode=1, gamma=gap_input, gap_multiplier=multiplier,
                                  **empirical_schedule(parameters, prefix, source.k, gap_input)))
            if config.get('clean_pooling'):
                # Clean pooling: the shared pool receives only records after certification.
                for prefix, method in enumerate(['LC-CLUB-U-clean', 'LC-CLUB-L-clean']):
                    specs.append(dict(method=method, policy_id=f'{method}_C{coefficient:g}{suffix}',
                                      kind='ac', q=uniform['admission_own_count'], shared_pool_mode=POOL_CACHE_MODE,
                                      q_source='derived_uniform_radius_crossing', prefix_policy=prefix,
                                      admission_mode=0, pooling_mode=0, gamma=gap_input, gap_multiplier=multiplier,
                                      **empirical_schedule(parameters, prefix, source.k, gap_input)))
            if config.get('global_gate'):
                specs.append(dict(method='LC-CLUB-L-global', policy_id=f'LC-CLUB-L-global_C{coefficient:g}{suffix}',
                                  kind='ac', global_gate=True, q=uniform['admission_own_count'],
                                  shared_pool_mode=POOL_CACHE_MODE,
                                  q_source='derived_uniform_radius_crossing', prefix_policy=1,
                                  admission_mode=0, pooling_mode=1, gamma=gap_input, gap_multiplier=multiplier,
                                  **empirical_schedule(parameters, 1, source.k, gap_input)))
            if config.get('phase'):
                specs.extend(phase_specs(config, source, parameters, coefficient))
        return specs
    for q in config['q_grid']:
        specs.append(dict(method='UniCLUB', kind='uniclub', q=q,
                          exploration_rounds=q * source.n, lambda_x=source.lambda_x,
                          delta=.05, L=context_envelope(config)))
        for prefix, method in enumerate(['LC-CLUB-U', 'LC-CLUB-L']):
            specs.append(dict(method=method, kind='ac', q=q, prefix_policy=prefix, shared_pool_mode=POOL_CACHE_MODE,
                              admission_mode=0, pooling_mode=1, gamma=source.gamma,
                              **certification_schedule(q, prefix, source.k)))
    return specs


def phase_specs(config, source, parameters, coefficient):
    """Unknown-gap LC-CLUB: resolution stages gamma_s = gamma_0 2^(-s/2) of length B q^s, q = 2^(alpha+1).

    gamma_0 = 2 * norm_bound is the largest possible separation; B = u times the uniform count at
    gamma_0. Neither the true gap nor the labels enter the schedule."""
    phase = config['phase']
    alpha = float(phase['alpha'])
    if not alpha > 0 or set(phase) - {'alpha'}:
        raise ValueError('phase requires only alpha > 0')
    growth = 2 ** (alpha + 1)
    gamma0 = 2. * parameters['norm_bound']
    base = source.n * empirical_schedule(parameters, 0, source.k, gamma0)['admission_own_count']
    starts, gammas, lengths = [1], [], []
    while starts[-1] <= config['rounds']:
        s = len(gammas)
        gammas.append(gamma0 * 2. ** (-s / 2))
        lengths.append(int(round(base * growth ** s)))
        starts.append(starts[-1] + lengths[-1])
    starts = starts[:-1]
    specs = []
    for prefix, method in enumerate(['Phase-LC-CLUB-U', 'Phase-LC-CLUB-L']):
        counts = [empirical_schedule(parameters, prefix, source.k, g)['admission_own_count'] for g in gammas]
        specs.append(dict(method=method, policy_id=f'{method}_C{coefficient:g}', kind='ac', phase=True,
                          q=counts[0], prefix_policy=prefix, shared_pool_mode=POOL_CACHE_MODE,
                          admission_mode=0, pooling_mode=1, phase_alpha=alpha, phase_gamma0=gamma0,
                          phase_base_rounds=base, stage_starts=starts, stage_gammas=gammas,
                          stage_counts=counts, radius_parameters_phase=dict(parameters),
                          certification_rule='phase_uniform_count' if prefix == 0 else 'phase_own_count',
                          certification_increment=1., admission_own_count=counts[0]))
    return specs


def edge_metrics(edges, labels):
    i, j = np.triu_indices(len(labels), 1)
    predicted, true = edges[i, j], labels[i] == labels[j]
    tp, fp = int(np.sum(predicted & true)), int(np.sum(predicted & ~true))
    return dict(edge_TP=tp, edge_FP=fp, edge_count=tp + fp,
                edge_precision=tp / (tp + fp) if tp + fp else None,
                edge_recall=tp / int(true.sum()))


class Policy:
    def __init__(self, spec, source, snapshot_grid=()):
        self.spec, self.source = dict(spec), source
        kind, n, d = spec['kind'], source.n, source.d
        if kind == 'ac' and spec.get('phase'):
            self.state = ac.new_state(n, d)
            self.pool_owner = np.arange(n, dtype=np.int64)
            self.stage = np.zeros(1, np.int64)
            self.stage_starts = np.asarray(spec['stage_starts'], np.int64)
            self.stage_gammas = np.asarray(spec['stage_gammas'], np.float64)
            self.stage_counts = np.asarray(spec['stage_counts'], np.int64)
            self.stage_admissions = np.zeros(len(self.stage_starts), np.int64)
        elif kind == 'ac':
            assert spec.get('admission_mode', 0) == 0 and spec.get('pooling_mode', 1) in (0, 1)
            assert spec.get('pooling_mode', 1) == 1 or not spec.get('global_gate')
            schedule = (empirical_schedule(spec['radius_parameters'], spec['prefix_policy'],
                                           source.k, spec['gamma'])
                        if 'radius_parameters' in spec else
                        certification_schedule(spec['q'], spec['prefix_policy'], source.k))
            self.spec.update(schedule)
            self.spec['shared_pool_mode'] = POOL_CACHE_MODE
            self.state = ac.new_state(n, d)
            self.pool_owner = np.arange(n, dtype=np.int64)
            self.reached = np.zeros(1, np.int64)
        elif kind in ('club', 'uniclub'):
            self.state = club.new_state(n, d)
        else:
            groups = np.arange(n) if spec['variant'] == 2 else source.labels if spec['variant'] == 3 else None
            self.state = sc.new_state(n, d, groups)
            if spec['variant'] < 2:
                self.sclub_cache = sclub_fast.build_cache(self.state, 1.)
        self.uniform_counts = np.zeros(n, np.int64)
        self.pre_regret = np.zeros(n)
        self.admission_hats = np.full((n, d), np.nan)
        self.snapshot_grid = np.asarray(snapshot_grid, np.int64)
        self.snapshot_hats = np.full((n, len(snapshot_grid), d), np.nan)
        self.snapshot_eigen = np.full((n, len(snapshot_grid)), np.nan)
        self.regret, self.forced, self.uniform_regret = 0., 0, 0.

    def step(self, batch, start, trace=False, regret_trace=None):
        cfg, st = self.spec, self.state
        if regret_trace is not None and (
                regret_trace.shape != (len(batch[-1]),) or regret_trace.dtype != np.float64
                or not regret_trace.flags.writeable):
            raise ValueError('regret_trace must be a writable float64 vector matching the batch')
        actions = np.empty(len(batch[-1]) if trace else 0, np.int64)
        if cfg['kind'] == 'ac' and cfg.get('phase'):
            self.regret += ac_loop_phase(*batch, *(st[k] for k in ac.FIELDS), cfg['prefix_policy'],
                                         self.stage_starts, self.stage_gammas, self.stage_counts,
                                         self.stage, self.stage_admissions, start,
                                         self.uniform_counts, self.pre_regret, self.admission_hats,
                                         self.snapshot_grid, self.snapshot_hats, self.snapshot_eigen,
                                         actions, self.source.reward_mode, self.pool_owner, regret_trace)
            self.forced = int(self.uniform_counts.sum())
        elif cfg['kind'] == 'ac' and cfg.get('global_gate'):
            self.regret += ac_loop_global(*batch, *(st[k] for k in ac.FIELDS), cfg['admission_own_count'],
                                   cfg['prefix_policy'], cfg['gamma'], start,
                                   self.uniform_counts, self.pre_regret, self.admission_hats,
                                   self.snapshot_grid, self.snapshot_hats, self.snapshot_eigen, actions,
                                   self.source.reward_mode, self.pool_owner, regret_trace, self.reached)
            self.forced = int(self.uniform_counts.sum())
        elif cfg['kind'] == 'ac':
            self.regret += ac_loop(*batch, *(st[k] for k in ac.FIELDS), cfg['admission_own_count'],
                                   cfg['prefix_policy'], cfg['gamma'], start,
                                   self.uniform_counts, self.pre_regret, self.admission_hats,
                                   self.snapshot_grid, self.snapshot_hats, self.snapshot_eigen, actions,
                                   self.source.reward_mode, self.pool_owner, regret_trace,
                                   cfg.get('pooling_mode', 1))
            self.forced = int(self.uniform_counts.sum())
        else:
            common = dict(start=start, q=0, beta=.5, beta_mode=2,
                          reward_mode=self.source.reward_mode, quadratic_bonus=0,
                          regret_trace=regret_trace, actions=actions if trace else None)
            if cfg['kind'] in ('club', 'uniclub'):
                extra = ({k: cfg[k] for k in ('exploration_rounds', 'lambda_x', 'delta', 'L')} if cfg['kind'] == 'uniclub'
                         else dict(test_unseen=cfg.get('test_unseen', 0)))
                result = club.run_kernel(*batch, st, alpha=1., **common, **extra)
            else:
                if cfg['variant'] < 2:
                    result = sclub_fast.run_kernel(*batch, st, cache=self.sclub_cache,
                        variant=cfg['variant'], alpha=1., alpha_p=np.sqrt(2), **common)
                else:
                    result = sc.run_kernel(*batch, st, variant=cfg['variant'], alpha=1., alpha_p=np.sqrt(2), **common)
            self.regret += float(result['regret'])
            self.forced += int(result['forced'])
            self.uniform_regret += float(result['prefix_regret'])
        return actions

    def metrics(self):
        st, cfg, source = self.state, self.spec, self.source
        result = dict(method=cfg['method'], q=cfg['q'], regret=self.regret, uniform_actions=self.forced,
                      pre_cert_regret=None, first_admission=None, last_admission=None,
                      admitted=None, admission_error_median=None, certified_error_median=None)
        for key in ('policy_id', 'q_source', 'radius_parameters', 'radius_cutoff',
                    'radius_at_admission', 'radius_before_admission', 'exploration_rule', 'exploration_rounds'):
            if key in cfg:
                result[key] = cfg[key]
        if cfg['kind'] == 'ac':
            ac.audit(st, pooling_mode=cfg.get('pooling_mode', 1))
            admitted = st['admitted']
            result.update(shared_pool_mode=POOL_CACHE_MODE,
                          shared_pool_count=int(len(np.unique(self.pool_owner[admitted]))))
            result.update({k: cfg[k] for k in
                           ('certification_rule', 'certification_increment', 'admission_own_count')})
            result.update(pre_cert_regret=float(self.pre_regret.sum()), admitted=int(admitted.sum()),
                          first_admission=int(st['admission_time'][admitted].min()) if admitted.any() else None,
                          last_admission=int(st['admission_time'][admitted].max()) if admitted.any() else None,
                          all_admitted=bool(admitted.all()), edge_semantics='direct_certified_edges')
            if admitted.any():
                result.update(admission_error_median=float(np.median(np.linalg.norm(
                    self.admission_hats[admitted] - source.theta[admitted], axis=1))),
                    certified_error_median=float(np.median(np.linalg.norm(
                        st['hats'][admitted] - source.theta[admitted], axis=1))))
            if cfg.get('phase'):
                k = int(self.stage[0])
                result.update(final_stage=k, final_stage_gamma=float(self.stage_gammas[k]),
                              final_stage_count=int(self.stage_counts[k]),
                              final_stage_start=int(self.stage_starts[k]),
                              stage_admissions=self.stage_admissions.tolist(),
                              uniform_count_max=int(self.uniform_counts.max()))
                if cfg['prefix_policy'] == 1:
                    assert not self.uniform_counts.any()
                else:
                    assert self.uniform_counts.max() <= self.stage_counts[k]
            else:
                expected = (np.minimum(st['counts'], cfg['admission_own_count'])
                            if cfg['prefix_policy'] == 0 else np.zeros(source.n))
                np.testing.assert_array_equal(self.uniform_counts, expected)
            result.update(edge_metrics(st['adj'], source.labels))
        else:
            (club if cfg['kind'] in ('club', 'uniclub') else sc).audit(st)
            groups = st['groups']
            result.update(n_clusters=len(np.unique(groups)), edge_semantics='effective_pool_pairs')
            result.update(edge_metrics(groups[:, None] == groups[None, :], source.labels))
            if cfg['kind'] in ('club', 'uniclub'):
                result['raw_graph'] = edge_metrics(st['adj'], source.labels)
            if cfg['kind'] == 'uniclub':
                result['calendar_prefix_regret'] = self.uniform_regret
        return result

    def saved_state(self):
        result = dict(self.state, uniform_counts=self.uniform_counts, pre_regret=self.pre_regret,
                      admission_hats=self.admission_hats, snapshot_hats=self.snapshot_hats,
                      snapshot_grid=self.snapshot_grid, snapshot_eigen=self.snapshot_eigen)
        if self.spec['kind'] == 'ac':
            result['pool_owner'] = self.pool_owner.copy()
            result['shared_pool_mode'] = POOL_CACHE_MODE
            result.update({k: self.spec[k] for k in
                           ('certification_rule', 'certification_increment', 'admission_own_count')})
            result['certification_counts'] = self.state['counts'] * self.spec['certification_increment']
            if 'radius_parameters' in self.spec:
                result['radius_parameters_json'] = json.dumps(self.spec['radius_parameters'], sort_keys=True)
        return result
