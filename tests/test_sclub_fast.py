import numpy as np
import pytest

from lcclub.baselines.kernels import sclub_experiment as reference
from lcclub.environment import Source
from tests.test_two_spaces import two_space_config


def cached_merge(module,st,cache,tau):
    n=len(st['groups'])
    return module._merge_candidates(tau,0,1.,np.sqrt(2),cache['bits'],cache['radius'],
        np.zeros(n,np.bool_),np.zeros(n),np.zeros(n,np.int64),
        *(st[k] for k in ['checked','groups','gV','ginv','gb','gc','gs','gtheta']))


@pytest.mark.parametrize('space,arrival', [
    ('unit_sphere','zipf'),
    ('constructed_h2a4b4','balanced_shuffle'),
    ('augmented_unit_sphere','user_blocks'),
])
@pytest.mark.parametrize('variant',[0,1])
def test_cached_sclub_matches_reference_actions_merges_and_every_state_field(space,arrival,variant):
    from lcclub import sclub_fast
    cfg=two_space_config(space, rounds=12000, block=1000,
                         reward_model='gaussian' if space=='unit_sphere' else 'bernoulli',
                         arrival={'model':arrival})
    source=Source(cfg,1.5,10)
    old,new=reference.new_state(100,10),reference.new_state(100,10)
    cache=sclub_fast.build_cache(new,1.)
    split_count=merge_count=0
    for start,batch in source.batches():
        actions=[np.empty(len(batch[-1]),np.int64) for _ in range(2)]
        traces=[np.empty(len(batch[-1])) for _ in range(2)]
        args=dict(alpha=1.,alpha_p=np.sqrt(2),variant=variant,start=start,
                  beta_mode=2,reward_mode=source.reward_mode)
        before=reference.run_kernel(*batch,old,actions=actions[0],regret_trace=traces[0],**args)
        after=sclub_fast.run_kernel(*batch,new,cache=cache,actions=actions[1],regret_trace=traces[1],**args)
        assert before==after
        split_count+=before['splits']
        merge_count+=before['merges']
        np.testing.assert_array_equal(actions[0],actions[1])
        np.testing.assert_array_equal(traces[0],traces[1])
        for field in reference.FIELDS:
            np.testing.assert_array_equal(old[field],new[field],err_msg=field)
    assert split_count>0 and merge_count>0


def test_cache_rechecks_time_dependent_frequency_even_when_parameters_do_not_change():
    from lcclub import sclub_fast
    
    
    st=reference.new_state(2,2,groups=np.array([0,1]))
    st['gc'][:]=[0,50]
    st['checked'][:]=True
    cache=sclub_fast.build_cache(st,1.)
    assert cached_merge(sclub_fast,st,cache,100)==0
    assert cached_merge(sclub_fast,st,cache,100000)==1
    np.testing.assert_array_equal(st['groups'],[0,0])


def test_sparse_candidate_scan_preserves_lexicographic_order_across_word_boundary():
    from lcclub import sclub_fast
    n=70
    old=reference.new_state(n,2,groups=np.arange(n))
    old['checked'][:]=True
    old['gc'][:]=100
    
    old['gtheta'][:,0]=np.arange(n)*10.
    old['gtheta'][[1,63,64,69],0]=[.0,.05,.1,.15]
    old['gb'][:]=old['gtheta']
    new={key:value.copy() for key,value in old.items()}
    full=np.zeros(n,np.bool_);rad=np.zeros(n);freq=np.zeros(n);eligible=np.zeros(n,np.int64)
    count=reference._collect_merge_candidates(10000,0,np.sqrt(2),old['checked'],
            old['groups'],old['gtheta'],old['gc'],old['gs'],full,rad,freq,eligible)
    expected=reference._merge_eligible_groups(count,10000,0,1.,np.sqrt(2),full,rad,freq,
            eligible,*(old[key] for key in ['groups','gV','ginv','gb','gc','gs','gtheta']))
    cache=sclub_fast.build_cache(new,1.)
    actual=cached_merge(sclub_fast,new,cache,10000)
    assert expected==actual and actual>0
    for field in reference.FIELDS:
        np.testing.assert_array_equal(old[field],new[field],err_msg=field)
