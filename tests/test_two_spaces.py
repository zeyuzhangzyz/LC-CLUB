import math

import numpy as np
import pytest

from lcclub.baselines.readable import environment as reference
from lcclub.environment import Source, context_envelope
from lcclub.policies import policy_specs
from tests.test_empirical import empirical_config


def two_space_config(space, **updates):
    cfg=dict(empirical_config(),rounds=2000,block=1000,users=100,clusters=10,
             d=10,arms=40,gap=.35 * math.sqrt(2.5) * math.sqrt(1.8),
             center_norm=1.,context_variance=0.,reward_sd=1.,arm_space=space)
    cfg.update(updates)
    return cfg


@pytest.mark.parametrize('space', ['constructed_h2a4b4', 'augmented_unit_sphere'])
def test_existing_geometry_and_preferences_are_reused_without_smoothing(space):
    cfg=two_space_config(space)
    source=Source(cfg,1.5,10)
    theta,labels,gamma=reference.problem(n_users=100,n_clusters=10)
    np.testing.assert_array_equal(source.theta,theta)
    np.testing.assert_array_equal(source.labels,labels)
    assert source.gamma==gamma
    assert source.lambda_x==pytest.approx(1/18)
    assert context_envelope(cfg)==1.
    np.testing.assert_allclose(np.linalg.norm(theta,axis=1)**2,.9080162)
    first=theta[::10]
    distances=np.linalg.norm(first[:,None]-first[None,:],axis=2)
    assert np.min(distances[np.triu_indices(10,1)])==pytest.approx(gamma)
    for start,(X,means,noise,choices,users) in source.batches():
        expected=reference.smoothed_menus(len(users),40,10,space,
                                         np.random.SeedSequence(10, spawn_key=(2, 2, start)),noise_variance=0.)
        np.testing.assert_array_equal(X,expected)
        np.testing.assert_allclose(np.linalg.norm(X,axis=2),1.)
        np.testing.assert_allclose(X[:,:,0],1/np.sqrt(2))
        np.testing.assert_array_equal(means,np.einsum('tkd,td->tk',X,theta[users]))
        assert (means[:,0]+noise).min()<0 and (means[:,0]+noise).max()>1
    if space=='constructed_h2a4b4':
        a=np.linalg.norm(X[:,:,2:6],axis=2)
        b=np.linalg.norm(X[:,:,6:],axis=2)
        assert np.all((a==0) ^ (b==0))


def test_two_spaces_pair_arrivals_noise_and_uniform_choices():
    sources=[Source(two_space_config(s),1.5,10) for s in
             ('constructed_h2a4b4','augmented_unit_sphere')]
    np.testing.assert_array_equal(sources[0].probabilities,sources[1].probabilities)
    for left,right in zip(*(source.batches() for source in sources)):
        assert left[0]==right[0]
        for a,b in zip(left[1][2:],right[1][2:]):
            np.testing.assert_array_equal(a,b)
        assert not np.array_equal(left[1][0],right[1][0])
    for source in sources:
        specs=policy_specs(source.config,source)
        assert next(s for s in specs if s['method']=='UniCLUB')['L']==1.
        for spec in specs:
            if spec['kind']=='ac':
                assert spec['radius_parameters']['lambda_proxy']==pytest.approx(1/36)
                assert spec['radius_parameters']['noise_bound']==1.
                if spec['method']=='LC-CLUB-L':
                    assert spec['certification_increment']==pytest.approx(1/math.log(40))




def test_unknown_arm_space_is_rejected():
    with pytest.raises(ValueError,match='arm space'):
        Source(two_space_config('misspelled_space'),1.5,10)
