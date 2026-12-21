from __future__ import annotations
import numpy as np
from numba import njit
from .binary_protocol import stable_argmax, repo_beta, observe_reward, validate_probabilities
from .sclub_experiment import ucb_scores,rank1

PROTOCOL = 'direct-neighbor-pooling-stable-ties'

FIELDS=('V','inv','b','counts','Bcounts','hats','admitted',
        'admission_time','admission_count','adj','shared_V','shared_b','shared_count',
        'pool_V','pool_inv','pool_b','pool_count')




@njit(cache=True)
def _certificate(V,R,S,delta,N):
    ell=np.linalg.eigvalsh(V)[0]
    logdet=np.linalg.slogdet(V)[1]
    return R*np.sqrt(max(0.,logdet+2.*np.log(4.*N/delta)))/np.sqrt(ell)+S/ell

def certificate_radius(V,R=.5,S=1.,delta=.05,N=100):
    return float(_certificate(V,R,S,delta,N))


@njit(cache=True)
def choose_arm(contexts, inverse, estimate, beta, quadratic_bonus=0):
    
    return stable_argmax(ucb_scores(contexts, inverse, estimate, beta, quadratic_bonus))


@njit(cache=True)
def _update_private_statistics(user, x, xx, xy, V, inv, b, counts, hats, Bcounts):
    
    V[user] += xx
    b[user] += xy
    counts[user] += 1
    rank1(inv[user], x)
    hats[user] = inv[user] @ b[user]
    if x.shape[0] >= 10 and np.sum(x[6:10] ** 2) > .4:
        Bcounts[user] += 1


@njit(cache=True)
def _add_observation_to_shared_pools(
    user, x, xx, xy, adj, shared_V, shared_b, shared_count,
    pool_V, pool_inv, pool_b, pool_count,
):
    
    
    
    shared_V[user] += xx
    shared_b[user] += xy
    shared_count[user] += 1
    for owner in range(len(pool_count)):
        if owner == user or adj[owner, user]:
            pool_V[owner] += xx
            pool_b[owner] += xy
            pool_count[owner] += 1
            rank1(pool_inv[owner], x)


def add_observation_to_shared_pools(st, user, x, reward):
    
    xx = np.outer(x, x)
    xy = x * reward
    _add_observation_to_shared_pools(
        user, x, xx, xy,
        st['adj'], st['shared_V'], st['shared_b'], st['shared_count'],
        st['pool_V'], st['pool_inv'], st['pool_b'], st['pool_count'],
    )


@njit(cache=True)
def _choose_action(
    context, user, tau, q, prefix_policy, choices,
    inv, b, counts, hats, admitted, pool_inv, pool_b, pool_count,
):
    
    dimension = b.shape[1]
    in_private_uniform_prefix = (
        (not admitted[user]) and prefix_policy == 0 and counts[user] < q
    )
    if in_private_uniform_prefix:
        return int(choices), True
    if admitted[user]:
        shared_estimate = pool_inv[user] @ pool_b[user]
        beta = repo_beta(pool_count[user], tau, dimension)
        return choose_arm(context, pool_inv[user], shared_estimate, beta), False
    beta = repo_beta(counts[user], tau, dimension)
    return choose_arm(context, inv[user], hats[user], beta), False


@njit(cache=True)
def _should_admit_user(user, counts, admitted, q, admission_mode, grid,
                       gamma, R, S, delta, N, V):
    
    if admitted[user]:
        return False
    if admission_mode == 0:
        return counts[user] >= q
    return counts[user] % grid == 0 and _certificate(V[user], R, S, delta, N) < gamma / 4.

def new_state(N=100,d=10):
    I=np.repeat(np.eye(d)[None],N,axis=0)
    return dict(V=I.copy(),inv=I.copy(),b=np.zeros((N,d)),counts=np.zeros(N,np.int64),
        Bcounts=np.zeros(N,np.int64),hats=np.zeros((N,d)),admitted=np.zeros(N,np.bool_),
        admission_time=np.full(N,-1,np.int64),admission_count=np.zeros(N,np.int64),
        adj=np.zeros((N,N),np.bool_),
        shared_V=np.zeros((N,d,d)),shared_b=np.zeros((N,d)),shared_count=np.zeros(N,np.int64),
        pool_V=I.copy(),pool_inv=I.copy(),pool_b=np.zeros((N,d)),pool_count=np.zeros(N,np.int64))

@njit(cache=True)
def _admit(i,tau,gamma,V,b,counts,hats,admitted,
            admission_time,admission_count,adj,shared_V,shared_b,shared_count,
            pool_V,pool_inv,pool_b,pool_count,pooling_mode):
    if admitted[i]:return
    N,d=b.shape;I=np.eye(d)
    admission_time[i]=tau;admission_count[i]=counts[i]
    if pooling_mode==1:
        shared_V[i]=V[i]-I;shared_b[i]=b[i].copy();shared_count[i]=counts[i]
    else:
        shared_V[i]=np.zeros((d,d));shared_b[i]=np.zeros(d);shared_count[i]=0
    pool_V[i]=I+shared_V[i];pool_b[i]=shared_b[i].copy();pool_count[i]=shared_count[i]
    cutoff=gamma*gamma/4.
    for j in range(N):
        if j==i or not admitted[j]:continue
        if np.sum((hats[i]-hats[j])**2)<=cutoff:
            adj[i,j]=True;adj[j,i]=True
            pool_V[i]+=shared_V[j];pool_b[i]+=shared_b[j];pool_count[i]+=shared_count[j]
            pool_V[j]+=shared_V[i];pool_b[j]+=shared_b[i];pool_count[j]+=shared_count[i]
            pool_inv[j]=np.linalg.inv(pool_V[j])
    admitted[i]=True
    pool_inv[i]=np.linalg.inv(pool_V[i])

def admit_user(st,i,time,gamma,pooling_mode=1):
    
    keys=('V','b','counts','hats','admitted','admission_time',
          'admission_count','adj','shared_V','shared_b','shared_count','pool_V','pool_inv','pool_b','pool_count')
    if pooling_mode not in (0,1):raise ValueError('Invalid pooling mode')
    _admit(i,time,gamma,*(st[k] for k in keys),pooling_mode)

@njit(cache=True)
def _kernel(X,means,draws,choices,users,V,inv,b,counts,Bcounts,hats,admitted,
            admission_time,admission_count,adj,shared_V,shared_b,shared_count,
            pool_V,pool_inv,pool_b,pool_count,q,prefix_policy,admission_mode,pooling_mode,gamma,
           grid,R,S,delta,start,reward_mode):
    
    N,d=b.shape
    regret=0.;prefix_regret=0.;forced=0;reward_sum=0.;reward_sq_sum=0.
    admissions=0;shared_actions=0;decision_sample_sum=0.

    for offset in range(len(users)):
        tau=start+offset+1
        user=users[offset]
        was_admitted=admitted[user]

        
        arm,in_private_uniform_prefix=_choose_action(
            X[offset], user, tau, q, prefix_policy, choices[offset],
            inv, b, counts, hats, admitted, pool_inv, pool_b, pool_count,
        )
        if in_private_uniform_prefix:
            forced+=1
        elif was_admitted:
            shared_actions+=int(np.any(adj[user]))
            decision_sample_sum+=pool_count[user]

        
        instantaneous_regret=np.max(means[offset])-means[offset,arm]
        regret+=instantaneous_regret
        if in_private_uniform_prefix:
            prefix_regret+=instantaneous_regret

        
        x=X[offset,arm]
        reward=observe_reward(means[offset,arm],draws[offset],reward_mode)
        reward_sum+=reward
        reward_sq_sum+=reward*reward
        xx=np.outer(x,x)
        xy=x*reward
        _update_private_statistics(user,x,xx,xy,V,inv,b,counts,hats,Bcounts)

        
        if was_admitted:
            _add_observation_to_shared_pools(
                user,x,xx,xy,adj,shared_V,shared_b,shared_count,
                pool_V,pool_inv,pool_b,pool_count,
            )
            continue

        
        if _should_admit_user(
            user,counts,admitted,q,admission_mode,grid,gamma,R,S,delta,N,V,
        ):
            _admit(user,tau,gamma,V,b,counts,hats,admitted,
                   admission_time,admission_count,
                   adj,shared_V,shared_b,shared_count,pool_V,pool_inv,pool_b,pool_count,pooling_mode)
            admissions+=1

    return (regret,prefix_regret,forced,reward_sum,reward_sq_sum,admissions,
            shared_actions,decision_sample_sum)

def step_batch(st,X,means,draws,choices,users,q=500,prefix_policy=0,admission_mode=0,
               gamma=.7424621202458749,grid=50,R=.5,S=1.,delta=.05,start=0,pooling_mode=1,
               reward_mode=1):
    if admission_mode==0 and q<1:raise ValueError('Fixed-quota admission requires q>=1')
    if pooling_mode not in (0,1):raise ValueError('Invalid pooling mode')
    if grid<1 or not (0<delta<1) or gamma<=0:raise ValueError('Invalid certificate settings')
    if reward_mode==1:
        validate_probabilities(means)
        if np.any(draws<0.) or np.any(draws>=1.):raise ValueError('Feedback draws must be in [0,1)')
    elif reward_mode!=0 or not np.all(np.isfinite(means)) or not np.all(np.isfinite(draws)):
        raise ValueError('Gaussian feedback requires finite means and innovations')
    result=_kernel(X,means,draws,choices,users,*(st[k] for k in FIELDS),q,prefix_policy,admission_mode,pooling_mode,
                   gamma,grid,R,S,delta,start,reward_mode)
    return dict(zip(('regret','prefix_regret','forced','reward_sum','reward_sq_sum','admissions',
                     'shared_actions','decision_sample_sum'),result))

def audit(st,atol=1e-7,pooling_mode=1):
    if pooling_mode not in (0,1):raise ValueError('Invalid pooling mode')
    N,d=st['b'].shape;I=np.eye(d)
    np.testing.assert_allclose(st['inv']@st['V'],np.repeat(I[None],N,axis=0),atol=atol,rtol=atol)
    np.testing.assert_allclose(np.einsum('nij,nj->ni',st['inv'],st['b']),st['hats'],atol=atol,rtol=atol)
    np.testing.assert_array_equal(st['adj'],st['adj'].T)
    assert not st['adj'].diagonal().any()
    assert not st['adj'][~st['admitted']].any()
    for i in range(N):
        if not st['admitted'][i]:
            assert st['shared_count'][i]==0
            np.testing.assert_allclose(st['shared_V'][i],0.,atol=atol)
            continue
        if pooling_mode==1:
            dv=st['V'][i]-I;db=st['b'][i];dc=st['counts'][i]
            np.testing.assert_allclose(st['shared_V'][i],dv,atol=atol,rtol=atol)
            np.testing.assert_allclose(st['shared_b'][i],db,atol=atol,rtol=atol)
            assert st['shared_count'][i]==dc
        else:
            assert st['shared_count'][i]==st['counts'][i]-st['admission_count'][i]
        owners=st['adj'][i].copy();owners[i]=True
        np.testing.assert_allclose(st['pool_V'][i],I+st['shared_V'][owners].sum(axis=0),atol=atol,rtol=atol)
        np.testing.assert_allclose(st['pool_b'][i],st['shared_b'][owners].sum(axis=0),atol=atol,rtol=atol)
        np.testing.assert_allclose(st['pool_inv'][i]@st['pool_V'][i],I,atol=atol,rtol=atol)
        assert st['pool_count'][i]==st['shared_count'][owners].sum()

def metrics(st,labels,theta,gamma):
    
    ij=np.triu_indices(len(labels),1);same=labels[ij[0]]==labels[ij[1]];edge=st['adj'][ij]
    tp=np.sum(edge&same);fp=np.sum(edge&~same);fn=np.sum(~edge&same)
    selected=st['admitted']
    radius=np.array([certificate_radius(V,N=len(labels)) for V in st['V']])
    ee=np.linalg.norm(st['hats']-theta,axis=1)
    admitted_errors=ee[selected]
    return dict(admitted=int(selected.sum()),edge_count=int(edge.sum()),edge_TP=int(tp),edge_FP=int(fp),
                edge_recall=float(tp/max(1,same.sum())),edge_precision=float(tp/max(1,tp+fp)),
                edge_F1=float(2*tp/max(1,2*tp+fp+fn)),users_with_neighbors=int(np.sum(st['adj'].any(axis=1))),
                degree_mean=float(st['adj'].sum(axis=1).mean()),
                lambda_full=float(np.median(np.linalg.eigvalsh(st['V'])[:,0])),
                lambda_B=float(np.median(np.linalg.eigvalsh(st['V'][:,6:,6:])[:,0])),
                error_full=float(np.median(ee)),
                admitted_current_error_median=float(np.median(admitted_errors)) if selected.any() else np.nan,
                admitted_current_quarter_actual_pass=int(np.sum(admitted_errors<gamma/4.)),
                admitted_current_quarter_radius_pass=int(np.sum(radius[selected]<gamma/4.)),
                current_radius_median=float(np.median(radius)),current_radius_min=float(radius.min()),
                mean_B_pulls=float(st['Bcounts'].mean()),count_min=int(st['counts'].min()),count_max=int(st['counts'].max()),
                first_admission=int(st['admission_time'][selected].min()) if selected.any() else -1,
                last_admission=int(st['admission_time'][selected].max()) if selected.any() else -1)
