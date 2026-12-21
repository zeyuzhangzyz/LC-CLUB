import json
from pathlib import Path

import numpy as np
import pytest

from lcclub.arrivals import ArrivalSchedule
from lcclub.environment import Source
from lcclub.policies import policy_specs

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
LABELS = np.repeat(np.arange(10), 20)


def ranks_of(schedule, users):
    rank = np.empty(schedule.n, np.int64)
    rank[schedule.user_order] = np.arange(schedule.n)
    return rank[users]


@pytest.mark.parametrize('settings', [dict(model='staggered_entry', entry_fraction=.5),
                                      dict(model='churn', window_fraction=.2)])
def test_active_range_arrivals(settings):
    a = ArrivalSchedule(LABELS, 200_000, 0., 10, settings)
    users = a.generate()
    t = np.arange(len(users))
    r = ranks_of(a, users)
    assert (a.starts[r] <= t).all() and (t < a.starts[r] + a.window).all()
    np.testing.assert_array_equal(users, ArrivalSchedule(LABELS, 200_000, 0., 10, settings).generate())
    assert np.bincount(users, minlength=len(LABELS)).min() > 0
    json.dumps(a.metadata())


def test_staggered_entry_never_arrives_before_joining():
    a = ArrivalSchedule(LABELS, 100_000, 0., 11, dict(model='staggered_entry', entry_fraction=.5))
    r = ranks_of(a, a.generate())
    first = np.array([np.flatnonzero(r == k)[0] for k in range(len(LABELS))])
    assert (first >= a.starts).all() and first[0] == 0
    assert a.starts[-1] < 50_000 <= a.starts[-1] + 50_000 // len(LABELS) + 1


def test_zipf_shift_redraws_ranks_each_epoch():
    a = ArrivalSchedule(LABELS, 40_000, 1., 12, dict(model='zipf_shift', epoch_rounds=10_000))
    users = a.generate()
    assert a.epoch_probabilities.shape == (4, len(LABELS))
    np.testing.assert_allclose(a.epoch_probabilities.sum(1), 1.)
    assert not np.allclose(a.epoch_probabilities[0], a.epoch_probabilities[1])
    top = [np.bincount(users[e * 10_000:(e + 1) * 10_000], minlength=len(LABELS)).argmax() for e in range(4)]
    assert top == [int(p.argmax()) for p in a.epoch_probabilities]
    json.dumps(a.metadata())


def perturbed_config(rounds=2_000):
    cfg = json.loads((CONFIGS / 'unit_sphere_zipf_0.json').read_text())
    cfg.update(rounds=rounds, seeds=[10], arm_space='perturbed_h2a4', context_variance=.1, center_norm=1.)
    return cfg


def test_perturbed_contexts():
    source = Source(perturbed_config(), 0., 10)
    assert source.lambda_x == .1 and source.theta.shape == (1000, 10)
    X = np.concatenate([batch[0] for _, batch in source.batches()])
    second = np.einsum('tki,tkj->ij', X, X) / (X.shape[0] * X.shape[1])
    np.testing.assert_allclose(np.diag(second)[6:], .1, rtol=.05)
    np.testing.assert_allclose(np.diag(second)[:6], 1 / 6 + .1, rtol=.05)
    assert np.abs(X[:, :, 6:].mean()) < .01


def test_gap_multiplier_scales_only_the_lc_gap_input():
    cfg = json.loads((CONFIGS / 'unit_sphere_zipf_0.json').read_text())
    cfg.pop('selected_policy_ids')
    source = Source(dict(cfg, rounds=1_000), 0., 10, generate_users=False)
    plain = {s['policy_id']: s for s in policy_specs(cfg, source)}
    cfg['certification'] = dict(cfg['certification'], gap_multiplier=1.5)
    scaled = {s['policy_id']: s for s in policy_specs(cfg, source)}
    assert plain['LC-CLUB-L_C0.5']['gamma'] == source.gamma
    assert scaled['LC-CLUB-L_C0.5_g1.5']['gamma'] == pytest.approx(1.5 * source.gamma)
    assert (scaled['LC-CLUB-L_C0.5_g1.5']['admission_own_count']
            < plain['LC-CLUB-L_C0.5']['admission_own_count'])
    for name in ('LinUCB', 'CLUB', 'SCLUB', 'Oracle'):
        assert scaled[name] == plain[name]


def test_phase_policies_refine_without_the_gap():
    from lcclub.policies import Policy
    cfg = json.loads((CONFIGS / 'unit_sphere_zipf_0.json').read_text())
    cfg.pop('selected_policy_ids')
    cfg.update(rounds=1_000_000, users=20, seeds=[10], phase=dict(alpha=1.))
    source = Source(cfg, 0., 10)
    specs = {s['policy_id']: s for s in policy_specs(cfg, source) if s.get('phase')}
    assert set(specs) == {'Phase-LC-CLUB-U_C0.5', 'Phase-LC-CLUB-L_C0.5'}
    for spec in specs.values():
        assert spec['stage_gammas'][0] == 2. and spec['stage_starts'][0] == 1
        assert all(np.diff(spec['stage_counts']) >= 0) and len(spec['stage_starts']) == 4
        assert 'gamma' not in spec
        policy = Policy(spec, source)
        for start, batch in source.batches():
            policy.step(batch, start)
        st, k = policy.state, int(policy.stage[0])
        assert k == 3 and spec['stage_gammas'][k] < source.gamma
        ready = (policy.uniform_counts if spec['prefix_policy'] == 0 else st['counts']) >= spec['stage_counts'][k]
        np.testing.assert_array_equal(st['admitted'], ready)
        assert not st['adj'][~st['admitted']].any() and (st['adj'] == st['adj'].T).all()
        same = source.labels[:, None] == source.labels[None, :]
        assert not (st['adj'] & ~same).any()
        metrics = policy.metrics()
        assert metrics['final_stage'] == 3 and sum(metrics['stage_admissions']) >= metrics['admitted']
        # U: every stage admits agents; L: its higher counts are first reached in stage 2.
        assert all(a > 0 for a in metrics['stage_admissions'][:3]) or (
            spec['prefix_policy'] == 1 and metrics['stage_admissions'][2] > 0)
        if spec['prefix_policy'] == 0:
            # Each agent re-explores at every stage, up to the current threshold only.
            assert metrics['admitted'] == 20 and policy.uniform_counts.max() == spec['stage_counts'][k]
        else:
            assert not policy.uniform_counts.any()


def pllm_config(**extra):
    meta = json.loads(str(np.load(Path(__file__).resolve().parents[1] / 'data/pllm_catalog.npz')['meta']))
    cfg = json.loads((CONFIGS / 'unit_sphere_zipf_0.json').read_text())
    cfg.pop('preference_centers'); cfg.pop('selected_policy_ids')
    cfg.update(arm_space='pllm', arms=8, d=10, clusters=10, users=20, rounds=2_000, seeds=[10],
               reward_model='centered_bernoulli', pllm_catalog='data/pllm_catalog.npz', gap=meta['gap'],
               theta_protocol='fixed', global_model=True, **extra)
    return cfg


PLLM_CATALOG = Path(__file__).resolve().parents[1] / 'data/pllm_catalog.npz'


@pytest.mark.skipif(not PLLM_CATALOG.exists(), reason='data/pllm_catalog.npz not built (see README)')
def test_pllm_environment_and_centred_feedback():
    from lcclub.baselines.kernels.binary_protocol import observe_reward
    assert observe_reward(.2, .69, 2) == .5 and observe_reward(.2, .71, 2) == -.5
    source = Source(pllm_config(), 0., 10)
    assert source.reward_mode == 2 and source.k == 8 and source.lambda_x > 0
    np.testing.assert_array_equal(source.labels, np.repeat(np.arange(10), 2))
    for _, (X, means, noise, choices, users) in source.batches():
        assert X.shape == (len(users), 8, 10) and np.abs(means).max() <= .5
        assert np.linalg.norm(X, axis=-1).max() <= 1 + 1e-12 and ((noise >= 0) & (noise < 1)).all()
    mix = Source(pllm_config(persona_mode='dirichlet', persona_alpha=.05), 0., 10)
    assert not np.allclose(mix.theta, source.theta)
    np.testing.assert_array_equal(mix.labels, source.labels)
    specs = {s['policy_id']: s for s in policy_specs(pllm_config(), source)}
    assert specs['LinUCB-One']['variant'] == 4
