import numpy as np
from numba import njit
from sklearn.metrics import adjusted_rand_score
from .environment import problem, make_menus, metrics as private_metrics
from .binary_protocol import stable_argmax, repo_beta, observe_reward, validate_probabilities

FIELDS=('V','inv','b','counts','Bcounts','hats','groups','gV','ginv','gb',
        'gc','gs','gtheta','checked','pivot','pc')

@njit(cache=True)
def ucb_scores(X,inv,theta,beta,quadratic_bonus=0):
    K,d=X.shape; out=np.empty(K)
    for j in range(K):
        pr=0.; v=0.
        for r in range(d):
            pr+=X[j,r]*theta[r]
            if X[j,r]!=0.:
                z=0.
                for c in range(d): z+=inv[r,c]*X[j,c]
                v+=X[j,r]*z
        out[j]=pr+beta*(max(0.,v) if quadratic_bonus else np.sqrt(max(0.,v)))
    return out


@njit(cache=True)
def choose_arm(contexts, inverse, estimate, beta, quadratic_bonus=0):
    
    return stable_argmax(ucb_scores(contexts, inverse, estimate, beta, quadratic_bonus))

@njit(cache=True)
def rank1(inv,x):
    w=inv@x
    inv-=np.outer(w,w)/(1.+x@w)

@njit(cache=True)
def radius(n): return np.sqrt((1.+np.log(1.+n))/(1.+n))

@njit(cache=True)
def _split(i,V,b,counts,hats,groups,gV,ginv,gb,gc,gs,gtheta,pivot,pc):
    old=groups[i]
    if gs[old]<=1: return old
    new=0
    while gs[new]>0: new+=1
    d=b.shape[1]
    gV[new]=V[i].copy(); gb[new]=b[i].copy(); gc[new]=counts[i]; gs[new]=1
    ginv[new]=np.linalg.inv(gV[new]); gtheta[new]=ginv[new]@gb[new]
    pivot[new]=hats[i].copy(); pc[new]=counts[i]
    gV[old]-=V[i]-np.eye(d); gb[old]-=b[i]; gc[old]-=counts[i]; gs[old]-=1
    ginv[old]=np.linalg.inv(gV[old]); gtheta[old]=ginv[old]@gb[old]
    groups[i]=new
    return new

@njit(cache=True)
def _merge(j,k,groups,gV,ginv,gb,gc,gs,gtheta):
    if j==k or gs[j]==0 or gs[k]==0: return
    for i in range(len(groups)):
        if groups[i]==k: groups[i]=j
    d=gb.shape[1]
    gV[j]+=gV[k]-np.eye(d); gb[j]+=gb[k]; gc[j]+=gc[k]; gs[j]+=gs[k]
    gs[k]=0; gc[k]=0
    gV[k]=np.eye(d); ginv[k]=np.eye(d); gb[k]=0.; gtheta[k]=0.
    ginv[j]=np.linalg.inv(gV[j]); gtheta[j]=ginv[j]@gb[j]
    


@njit(cache=True)
def _reset_phase_if_needed(tau, variant, checked, pivot, pc, gs, gc, gtheta):
    
    phase_key = tau + 1 if variant == 0 else tau
    if variant < 2 and (phase_key & (phase_key - 1)) == 0:
        checked[:] = False
        for group in range(len(gs)):
            if gs[group] > 0:
                pivot[group] = gtheta[group].copy()
                pc[group] = gc[group]


@njit(cache=True)
def _select_group_action(context, user, tau, q, beta, beta_mode,
                         choices, groups, counts, ginv, gtheta, gc,
                         quadratic_bonus):
    
    group = groups[user]
    in_prefix = counts[user] < q
    if in_prefix:
        return int(choices), True, group, 0.

    selected_beta = beta
    dimension = gtheta.shape[1]
    if beta_mode == 1:
        selected_beta = beta * np.sqrt(
            dimension * np.log(1. + gc[group] / dimension)
            + 4. * np.log(tau + 1.) + np.log(2.)
        ) + 1.
    elif beta_mode == 2:
        selected_beta = repo_beta(gc[group], tau, dimension)
    arm = choose_arm(context, ginv[group], gtheta[group], selected_beta, quadratic_bonus)
    return arm, False, group, selected_beta


@njit(cache=True)
def _update_user_and_group_statistics(user, group, x, reward, V, inv, b,
                                      counts, Bcounts, hats, gV, ginv, gb,
                                      gc, gtheta):
    
    xx = np.outer(x, x)
    xy = x * reward

    V[user] += xx
    b[user] += xy
    counts[user] += 1
    rank1(inv[user], x)
    hats[user] = inv[user] @ b[user]

    gV[group] += xx
    gb[group] += xy
    gc[group] += 1
    rank1(ginv[group], x)
    gtheta[group] = ginv[group] @ gb[group]

    if x.shape[0] >= 10 and np.sum(x[6:] ** 2) > .4:
        Bcounts[user] += 1


@njit(cache=True)
def _split_if_necessary(user, group, tau, alpha, alpha_p, variant,
                        V, b, counts, hats, groups, gV, ginv, gb, gc, gs,
                        gtheta, pivot, pc):
    
    if gs[group] <= 1:
        return 0

    if variant == 0:
        distance = np.sum((hats[user] - pivot[group]) ** 2)
        limit = alpha * (radius(counts[user]) + radius(pc[group]))
        frequency_violation = False
        for other in range(len(groups)):
            if groups[other] == group:
                if abs(counts[other] - counts[user]) / tau > 2. * alpha_p * radius(tau):
                    frequency_violation = True
                    break
    else:
        distance = np.sum((hats[user] - gtheta[group]) ** 2)
        limit = alpha * (radius(counts[user]) + radius(gc[group]))
        frequency_violation = abs(
            counts[user] / tau - gc[group] / (gs[group] * tau)
        ) > alpha_p * radius(tau)

    if distance > limit * limit or frequency_violation:
        _split(user, V, b, counts, hats, groups, gV, ginv, gb, gc, gs,
               gtheta, pivot, pc)
        return 1
    return 0


@njit(cache=True)
def _collect_merge_candidates(tau, variant, alpha_p, checked, groups, gtheta,
                              gc, gs, fullchecked, group_radius, group_freq,
                              eligible):
    
    fullchecked[:] = gs > 0
    for user in range(len(groups)):
        if not checked[user]:
            fullchecked[groups[user]] = False

    eligible_count = 0
    for group in range(len(gs)):
        if fullchecked[group] and gs[group] > 0:
            eligible[eligible_count] = group
            eligible_count += 1
            group_radius[group] = radius(gc[group])
            group_freq[group] = gc[group] / (gs[group] * tau)
    return eligible_count


@njit(cache=True)
def _merge_eligible_groups(eligible_count, tau, variant, alpha, alpha_p,
                           fullchecked, group_radius, group_freq, eligible,
                           groups, gV, ginv, gb, gc, gs, gtheta):
    
    merges = 0
    frequency_limit = alpha_p * radius(tau)
    if variant == 1:
        frequency_limit *= .5

    for left_index in range(eligible_count):
        left = eligible[left_index]
        if not fullchecked[left] or gs[left] == 0:
            continue
        for right_index in range(left_index + 1, eligible_count):
            right = eligible[right_index]
            if not fullchecked[right] or gs[right] == 0:
                continue
            parameter_limit = .5 * alpha * (group_radius[left] + group_radius[right])
            if abs(group_freq[left] - group_freq[right]) >= frequency_limit:
                continue
            distance = 0.
            for coordinate in range(gtheta.shape[1]):
                difference = gtheta[left, coordinate] - gtheta[right, coordinate]
                distance += difference * difference
                if distance >= parameter_limit * parameter_limit:
                    break
            if distance < parameter_limit * parameter_limit:
                _merge(left, right, groups, gV, ginv, gb, gc, gs, gtheta)
                merges += 1
                fullchecked[right] = False
                group_radius[left] = radius(gc[left])
                group_freq[left] = gc[left] / (gs[left] * tau)
    return merges

@njit(cache=True, nogil=True)
def kernel(X,means,noise,choices,users,V,inv,b,counts,Bcounts,hats,groups,gV,ginv,gb,
           gc,gs,gtheta,checked,pivot,pc,q,beta,alpha,alpha_p,variant,global_start,beta_mode=2,reward_mode=0,quadratic_bonus=0,
           regret_trace=None,actions=None):
    N,d=b.shape
    regret=0.; prefix_regret=0.; forced=0; splits=0; merges=0
    reward_sum=0.; reward_sq_sum=0.; beta_sum=0.
    fullchecked=np.zeros(N,np.bool_)
    group_radius=np.zeros(N)
    group_freq=np.zeros(N)
    eligible=np.zeros(N,np.int64)
    for offset in range(len(users)):
        tau=global_start+offset+1

        
        _reset_phase_if_needed(tau,variant,checked,pivot,pc,gs,gc,gtheta)

        user=users[offset]
        arm,in_prefix,group,selected_beta=_select_group_action(
            X[offset],user,tau,q,beta,beta_mode,choices[offset],
            groups,counts,ginv,gtheta,gc,quadratic_bonus,
        )
        if in_prefix:
            forced+=1
        else:
            beta_sum+=selected_beta

        
        instantaneous_regret=np.max(means[offset])-means[offset,arm]
        regret+=instantaneous_regret
        if regret_trace is not None:
            regret_trace[offset]=regret
        if actions is not None:
            actions[offset]=arm
        if in_prefix:
            prefix_regret+=instantaneous_regret
        reward=observe_reward(means[offset,arm],noise[offset],reward_mode)
        reward_sum+=reward
        reward_sq_sum+=reward*reward

        
        _update_user_and_group_statistics(
            user,group,X[offset,arm],reward,V,inv,b,counts,Bcounts,hats,
            gV,ginv,gb,gc,gtheta,
        )
        if variant>=2:
            continue

        
        checked[user]=True
        splits+=_split_if_necessary(
            user,group,tau,alpha,alpha_p,variant,V,b,counts,hats,
            groups,gV,ginv,gb,gc,gs,gtheta,pivot,pc,
        )

        
        eligible_count=_collect_merge_candidates(
            tau,variant,alpha_p,checked,groups,gtheta,gc,gs,fullchecked,
            group_radius,group_freq,eligible,
        )
        merges+=_merge_eligible_groups(
            eligible_count,tau,variant,alpha,alpha_p,fullchecked,group_radius,
            group_freq,eligible,groups,gV,ginv,gb,gc,gs,gtheta,
        )

    return (regret,prefix_regret,forced,splits,merges,reward_sum,
            reward_sq_sum,beta_sum)


def new_state(N=100,d=10,groups=None):
    V=np.repeat(np.eye(d)[None],N,axis=0)
    if groups is None: groups=np.zeros(N,np.int64)
    groups=np.asarray(groups,dtype=np.int64).copy()
    gs=np.bincount(groups,minlength=N)
    return dict(V=V,inv=V.copy(),b=np.zeros((N,d)),counts=np.zeros(N,np.int64),
                Bcounts=np.zeros(N,np.int64),hats=np.zeros((N,d)),groups=groups,
                gV=V.copy(),ginv=V.copy(),gb=np.zeros((N,d)),gc=np.zeros(N,np.int64),gs=gs,
                gtheta=np.zeros((N,d)),checked=np.zeros(N,np.bool_),pivot=np.zeros((N,d)),pc=np.zeros(N,np.int64))

def run_kernel(X,means,noise,choices,users,st,q=0,beta=.5,alpha=1.,alpha_p=2.,variant=0,start=0,beta_mode=2,reward_mode=0,quadratic_bonus=0,regret_trace=None,actions=None):
    if reward_mode==1:
        validate_probabilities(means)
        if np.any(noise<0.) or np.any(noise>=1.) or not np.all(np.isfinite(noise)):
            raise ValueError('Bernoulli random draws must be finite uniforms in [0,1)')
    vals=kernel(X,means,noise,choices,users,*(st[k] for k in FIELDS),q,beta,alpha,alpha_p,variant,start,beta_mode,reward_mode,quadratic_bonus,regret_trace,actions)
    return dict(zip(('regret','prefix_regret','forced','splits','merges','reward_sum','reward_sq_sum','beta_sum'),vals))

def audit(st,atol=2e-8):
    N,d=st['b'].shape
    np.testing.assert_allclose(st['inv']@st['V'],np.repeat(np.eye(d)[None],N,axis=0),atol=atol,rtol=atol)
    np.testing.assert_allclose(np.einsum('nij,nj->ni',st['inv'],st['b']),st['hats'],atol=atol,rtol=atol)
    assert st['gs'].sum()==N
    for j in range(N):
        ix=st['groups']==j
        assert st['gs'][j]==ix.sum()
        if not ix.any(): continue
        target=np.eye(d)+np.sum(st['V'][ix]-np.eye(d),axis=0)
        np.testing.assert_allclose(st['gV'][j],target,atol=atol,rtol=atol)
        np.testing.assert_allclose(st['gb'][j],st['b'][ix].sum(axis=0),atol=atol,rtol=atol)
        assert st['gc'][j]==st['counts'][ix].sum()
        np.testing.assert_allclose(st['ginv'][j]@st['gV'][j],np.eye(d),atol=atol,rtol=atol)
        np.testing.assert_allclose(st['gtheta'][j],st['ginv'][j]@st['gb'][j],atol=atol,rtol=atol)


def get_metrics(st,truth,theta,gamma,beta=.5,variant=0):
    met,inferred=private_metrics(st['V'],st['inv'],st['b'],truth,theta,gamma)
    met['private_ARI']=met['ARI']; met['private_F1']=met['F1']
    if variant!=2:
        labs=st['groups']; pairs=np.triu_indices(len(labs),1)
        same=truth[pairs[0]]==truth[pairs[1]]; pred=labs[pairs[0]]==labs[pairs[1]]
        tp=np.sum(same&pred); fp=np.sum(~same&pred); fn=np.sum(same&~pred)
        met['false_merge_pair_rate']=float(fp/max(1,np.sum(~same)))
        met['false_split_pair_rate']=float(fn/max(1,np.sum(same)))
        met['ARI']=adjusted_rand_score(truth,labs)
        met['F1']=2*tp/max(2*tp+fp+fn,1); met['n_clusters']=len(np.unique(labs))
    met['error_A']=float(np.median(np.linalg.norm(st['hats'][:,2:6]-theta[:,2:6],axis=1)))
    met['mean_B_pulls']=float(st['Bcounts'].mean())
    met['B_selection_fraction']=float(st['Bcounts'].sum()/max(1,st['counts'].sum()))
    met['group_B_norm']=float(np.mean(np.linalg.norm(st['gtheta'][st['groups'],6:],axis=1)))
    met['private_B_norm']=float(np.mean(np.linalg.norm(st['hats'][:,6:],axis=1)))
    
    ix=st['ginv'][st['groups']]; px=st['inv']
    met['B_bonus_group_RMS']=float(np.mean(beta*np.sqrt(.1*(ix[:,0,0]+ix[:,1,1])+.2*np.trace(ix[:,6:,6:],axis1=1,axis2=2))))
    met['B_bonus_private_RMS']=float(np.mean(beta*np.sqrt(.1*(px[:,0,0]+px[:,1,1])+.2*np.trace(px[:,6:,6:],axis1=1,axis2=2))))
    return met
