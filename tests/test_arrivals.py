import json

import numpy as np
import pytest

from lcclub.baselines.readable.environment import two_level_zipf_probabilities
from lcclub.environment import Source
from tests.test_empirical import empirical_config


def schedule(model, length=12, labels=(1, 0, 1, 0), seed=10, **settings):
    from lcclub.arrivals import ArrivalSchedule
    return ArrivalSchedule(np.asarray(labels), length, 1.5, seed,
                           dict(model=model, **settings))


@pytest.mark.parametrize('model', ['user_blocks', 'cluster_user_blocks'])
@pytest.mark.parametrize('seed', [10, 11])
def test_block_order_is_seeded_once_instead_of_sorted_user_ids(model, seed):
    plan = schedule(model, seed=seed)
    order = plan.generate()[::3]
    np.testing.assert_array_equal(np.sort(order), np.arange(4))
    np.testing.assert_array_equal(plan.generate(), np.repeat(order, 3))
    np.testing.assert_array_equal(plan.generate(), schedule(model, seed=seed).generate())
    state = plan.metadata()['order_seed']
    assert state['entropy'] == seed and state['spawn_key'] == (2, 0, 0)
    assert plan.metadata()['user_order'] == order.tolist()


def test_global_user_permutation_is_distinct_from_cluster_grouped_permutation():
    labels=np.repeat(np.arange(5),4)
    global_plan=schedule('user_blocks',length=200,labels=labels)
    clustered_plan=schedule('cluster_user_blocks',length=200,labels=labels)
    global_order=global_plan.generate()[::10]
    clustered_order=clustered_plan.generate()[::10]
    np.testing.assert_array_equal(np.sort(global_order),np.arange(20))
    np.testing.assert_array_equal(np.sort(clustered_order),np.arange(20))
    assert not np.array_equal(labels[global_order],np.repeat(np.arange(5),4))
    np.testing.assert_array_equal(labels[clustered_order],np.repeat(np.arange(5),4))
    assert not np.array_equal(clustered_order,np.arange(20))
    np.testing.assert_array_equal(np.bincount(global_plan.generate()),np.full(20,10))
    np.testing.assert_array_equal(np.bincount(clustered_plan.generate()),np.full(20,10))


def test_balanced_shuffle_has_exact_counts_and_is_not_user_blocks():
    arrivals=schedule('balanced_shuffle', length=400).generate()
    np.testing.assert_array_equal(np.bincount(arrivals, minlength=4), [100]*4)
    assert np.count_nonzero(np.diff(arrivals)) > 200
    np.testing.assert_array_equal(arrivals, schedule('balanced_shuffle', length=400).generate())
    assert not np.array_equal(arrivals, schedule('balanced_shuffle', length=400, seed=11).generate())


def test_cluster_blocks_hold_the_cluster_and_sample_members_with_replacement():
    labels=np.array([1,0,1,0])
    arrivals=schedule('cluster_blocks_random_users', length=1000).generate()
    np.testing.assert_array_equal(labels[arrivals], np.repeat([0,1],500))
    assert set(arrivals[:500])=={1,3} and set(arrivals[500:])=={0,2}
    assert np.count_nonzero(np.diff(arrivals[:500])) > 150
    assert np.count_nonzero(np.diff(arrivals[500:])) > 150


def test_permuted_blocks_visit_each_user_once_and_keep_each_cluster_together():
    labels=np.repeat(np.arange(5),4)
    plan=schedule('permuted_cluster_user_blocks', length=200, labels=labels)
    arrivals=plan.generate().reshape(20,10)
    np.testing.assert_array_equal(arrivals, np.repeat(arrivals[:,:1],10,axis=1))
    order=arrivals[:,0]
    np.testing.assert_array_equal(np.sort(order),np.arange(20))
    grouped=labels[order].reshape(5,4)
    assert np.all(grouped==grouped[:,:1])
    assert not np.array_equal(order,np.arange(20))
    assert not np.array_equal(order,schedule('permuted_cluster_user_blocks',length=200,
                                           labels=labels,seed=11).generate()[::10])
    assert plan.metadata()['user_order']==order.tolist()
    assert plan.metadata()['cluster_order']==grouped[:,0].tolist()


@pytest.mark.parametrize('model', ['balanced_shuffle','user_blocks',
    'cluster_user_blocks','permuted_cluster_user_blocks'])
def test_equal_counts_reject_nondivisible_horizon(model):
    with pytest.raises(ValueError,match='divisible'):
        schedule(model,length=13)


def test_cluster_blocks_reject_nondivisible_cluster_horizon():
    with pytest.raises(ValueError,match='divisible'):
        schedule('cluster_blocks_random_users',length=13)


def test_sine_law_matches_normalized_one_based_phase_weights():
    
    length,n,bins=120000,10,16
    draws=schedule('sine',length=length,labels=np.arange(n)).generate()
    t=np.arange(1,length+1)
    expected_weights=1+np.sin(np.arange(1,n+1)[None,:]/5+t[:,None]/30)
    expected_weights/=expected_weights.sum(axis=1,keepdims=True)
    phases=((t/30) % (2*np.pi)/(2*np.pi)*bins).astype(int)
    for phase in range(bins):
        mask=phases==phase
        expected=expected_weights[mask].sum(axis=0)
        observed=np.bincount(draws[mask],minlength=n)
        assert np.all(np.abs(observed-expected)<7*np.sqrt(expected)+5)
    np.testing.assert_array_equal(draws[:137],schedule('sine',length=137,labels=np.arange(n)).generate())


@pytest.mark.parametrize('settings', [dict(model='missing'), dict(model='sine',amplitude=1.1),
    dict(model='sine',time_scale=0),dict(model='sine',phase_step=float('nan')),
    dict(model='sine',typo=3),dict(model='user_blocks',amplitude=.5)])
def test_invalid_arrival_parameters_fail_before_allocating(settings):
    from lcclub.arrivals import ArrivalSchedule
    with pytest.raises(ValueError):
        ArrivalSchedule(np.array([0,0,1,1]),100_000_000,1.5,10,settings)


def test_source_dispatch_changes_only_arrivals_and_linear_means():
    cfg=empirical_config(rounds=2000,users=50,block=1000,reward_sd=1.)
    zipf_source=Source(cfg,1.5,10)
    probabilities = two_level_zipf_probabilities(
        zipf_source.labels, 1.5, np.random.SeedSequence(10, spawn_key=(2, 0, 0)))
    expected = np.random.default_rng(np.random.SeedSequence(10, spawn_key=(2, 1, 0)))
    np.testing.assert_array_equal(zipf_source.users, expected.choice(50, size=2000, p=probabilities))
    varied=Source(dict(cfg,arrival={'model':'balanced_shuffle'}),1.5,10)
    np.testing.assert_array_equal(np.bincount(varied.users,minlength=50),40)
    assert not np.array_equal(varied.users,zipf_source.users)
    for (_,a),(_,b) in zip(zipf_source.batches(),varied.batches()):
        for index in (0,2,3): np.testing.assert_array_equal(a[index],b[index])
    assert varied.seed_lineage()['arrival']['model']=='balanced_shuffle'
    assert 'arrivals_rank_seed' not in varied.seed_lineage()


def test_preparation_records_compact_orders_without_generating_arrivals():
    cfg=empirical_config(rounds=100_000_000,users=50,
                         arrival={'model':'permuted_cluster_user_blocks'})
    prepared=Source(cfg,1.5,10,generate_users=False)
    assert prepared.users is None
    assert len(prepared.arrival_metadata()['user_order'])==50
    assert len(json.dumps(prepared.arrival_metadata()))<4000


def test_sine_does_not_expose_a_stationary_probability_vector():
    cfg=empirical_config(arrival={'model':'sine'})
    source=Source(cfg,1.5,10,generate_users=False)
    assert source.probabilities is None
    assert source.arrival_metadata()['model']=='sine'


@pytest.mark.parametrize('model', ['zipf','sine','balanced_shuffle','user_blocks',
    'cluster_blocks_random_users','cluster_user_blocks','permuted_cluster_user_blocks'])
def test_compilation_warmup_does_not_apply_production_count_constraints(model):
    from lcclub.runner import warmup
    cfg=empirical_config(rounds=2000,users=50,arrival={'model':model})
    before=json.dumps(cfg,sort_keys=True)
    warmup(cfg)
    assert json.dumps(cfg,sort_keys=True)==before
