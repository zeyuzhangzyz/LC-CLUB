import numpy as np
import pytest

from lcclub.baselines.readable.ac_uniclub import ACUniCLUB
from lcclub.baselines.readable.club import CLUB
from lcclub.baselines.readable.sclub import SCLUB
from lcclub.baselines.readable.uniclub import UniCLUB
from lcclub.environment import Source
from lcclub.policies import Policy, policy_specs
from tests.test_two_spaces import two_space_config


@pytest.mark.parametrize('space',['constructed_h2a4b4','augmented_unit_sphere'])
def test_binary_source_uses_shared_uniform_draws_and_bernoulli_radius(space):
    cfg=two_space_config(space,reward_model='bernoulli')
    source=Source(cfg,1.5,10)
    rng=np.random.default_rng(np.random.SeedSequence(10, spawn_key=(2, 4, 0)))
    for _,(_,means,draws,_,users) in source.batches():
        np.testing.assert_array_equal(draws,rng.random(len(users)))
        assert means.min()>=0 and means.max()<=1
    for spec in policy_specs(cfg,source):
        if spec['kind']=='ac':
            assert spec['radius_parameters']['noise_bound']==.5


@pytest.mark.parametrize('space',['constructed_h2a4b4','augmented_unit_sphere'])
@pytest.mark.parametrize('method',['LinUCB','Oracle','CLUB','SCLUB','UniCLUB','LC-CLUB-U','LC-CLUB-L'])
def test_binary_policy_matches_readable_updates_every_round(space,method):
    cfg=two_space_config(space,rounds=240,block=60,users=20,reward_model='bernoulli')
    source=Source(cfg,1.5,10)
    spec=next(s for s in policy_specs(cfg,source) if s['method']==method)
    if method.startswith('LC-'):
        
        
        spec=dict(method=method,kind='ac',q=5,prefix_policy=int(method.endswith('-L')),
                  gamma=source.gamma)
        policy=Policy(spec,source)
        reference=ACUniCLUB(source.n,source.d,q=policy.spec['admission_own_count'],
                            gamma=source.gamma,prefix='linucb' if method.endswith('-L') else 'uniform')
        fields=('V','b','counts','hats','admitted','adj','shared_V','shared_b','shared_count')
    else:
        policy=Policy(spec,source)
        if method=='CLUB':
            reference=CLUB(source.n,source.d)
        elif method=='UniCLUB':
            reference=UniCLUB(source.n,source.d,**{k:spec[k] for k in
                              ('exploration_rounds','lambda_x','delta','L')})
        else:
            reference=SCLUB(source.n,source.d,variant={'LinUCB':'independent','Oracle':'oracle','SCLUB':'paper'}[method],
                             groups=source.labels if method=='Oracle' else None)
        fields=('V','b','counts','hats','groups','gV','gb','gc','gs')
    regret=0.
    for start,batch in source.batches():
        for j in range(len(batch[-1])):
            one=tuple(a[j:j+1] for a in batch)
            user,t=int(one[-1][0]),start+j+1
            arm=reference.recommend(user,one[0][0],t,int(one[3][0]))
            reward=float(one[2][0]<one[1][0,arm])
            reference.store_info(user,one[0][0,arm],reward)
            reference.update(user,t)
            regret+=float(one[1][0].max()-one[1][0,arm])
            policy.step(one,t-1)
            for name in fields:
                np.testing.assert_allclose(policy.state[name],getattr(reference,name),atol=1e-9)
    assert policy.regret==pytest.approx(regret)
    if method.startswith('LC-'):
        assert policy.state['admitted'].any()
