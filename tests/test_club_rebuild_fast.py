import numpy as np
import pytest

from lcclub.baselines.kernels import club_experiment as club


@pytest.mark.parametrize('topology',['complete','empty','chain','components','random'])
def test_component_rebuild_matches_reference_graph_and_pooled_state(topology):
    n,d=70,5
    rng=np.random.default_rng(92)
    adj=np.eye(n,dtype=bool)
    if topology=='complete':
        adj[:]=True
    elif topology=='chain':
        adj[np.arange(n-1),np.arange(1,n)]=True
        adj|=adj.T
    elif topology=='components':
        groups=np.arange(n)//7
        adj=groups[:,None]==groups[None,:]
    elif topology=='random':
        adj=rng.random((n,n))<.06
        adj|=adj.T
    old=club.new_state(n,d)
    noise=rng.normal(size=(n,d,d))
    old['V']+=noise@noise.transpose(0,2,1)
    old['b'][:]=rng.normal(size=(n,d))
    old['counts'][:]=rng.integers(1,100,size=n)
    old['adj'][:]=adj
    new={k:v.copy() for k,v in old.items()}
    fields=['adj','V','b','counts','groups','gV','ginv','gb','gc','gs','gtheta']
    club._rebuild_components(*(old[k] for k in fields))
    club._rebuild_components_fast(*(new[k] for k in fields))
    for field in club.FIELDS:
        np.testing.assert_array_equal(old[field],new[field],err_msg=field)
