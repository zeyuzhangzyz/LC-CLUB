import numpy as np
from numba import njit

from lcclub.baselines.kernels import sclub_experiment as sc
from lcclub.baselines.kernels.binary_protocol import (
    observe_reward, validate_probabilities,
)

MODE = 'parameter_pair_cache'


@njit(cache=True)
def _refresh_group(group,alpha,bits,radii,gc,gs,gtheta):
    n=len(gs)
    bits[group,:]=0
    column,mask=group//64,np.uint64(1)<<np.uint64(group%64)
    radii[group]=sc.radius(gc[group]) if gs[group]>0 else 0.
    for other in range(n):
        bits[other,column]&=~mask
        if other==group or gs[group]==0 or gs[other]==0:
            continue
        limit=.5*alpha*(radii[group]+radii[other])
        distance=0.
        for coordinate in range(gtheta.shape[1]):
            difference=gtheta[group,coordinate]-gtheta[other,coordinate]
            distance+=difference*difference
            if distance>=limit*limit:
                break
        if distance<limit*limit:
            bits[group,other//64]|=np.uint64(1)<<np.uint64(other%64)
            bits[other,column]|=mask


@njit(cache=True)
def _initialize_cache(alpha,bits,radii,gc,gs,gtheta):
    bits[:]=0
    for group in range(len(gs)):
        radii[group]=sc.radius(gc[group]) if gs[group]>0 else 0.
    for group in range(len(gs)):
        if gs[group]>0:
            _refresh_group(group,alpha,bits,radii,gc,gs,gtheta)


def build_cache(state,alpha):
    n=len(state['gs'])
    result=dict(bits=np.zeros((n,(n+63)//64),np.uint64),radius=np.zeros(n),alpha=alpha)
    _initialize_cache(alpha,result['bits'],result['radius'],state['gc'],state['gs'],state['gtheta'])
    return result


@njit(inline='always')
def _first_bit(word):
    
    shift=0
    if (word & np.uint64(0xffffffff))==0:
        word>>=np.uint64(32);shift+=32
    if (word & np.uint64(0xffff))==0:
        word>>=np.uint64(16);shift+=16
    if (word & np.uint64(0xff))==0:
        word>>=np.uint64(8);shift+=8
    if (word & np.uint64(0xf))==0:
        word>>=np.uint64(4);shift+=4
    if (word & np.uint64(0x3))==0:
        word>>=np.uint64(2);shift+=2
    if (word & np.uint64(0x1))==0:
        shift+=1
    return shift


@njit(cache=True)
def _merge_candidates(tau,variant,alpha,alpha_p,bits,radii,fullchecked,freq,eligible,
                       checked,groups,gV,ginv,gb,gc,gs,gtheta):
    fullchecked[:]=gs>0
    for user in range(len(groups)):
        if not checked[user]:
            fullchecked[groups[user]]=False
    eligible_bits=np.zeros(bits.shape[1],np.uint64)
    count=0
    for group in range(len(gs)):
        if fullchecked[group] and gs[group]>0:
            eligible[count]=group
            count+=1
            eligible_bits[group//64]|=np.uint64(1)<<np.uint64(group%64)
            freq[group]=gc[group]/(gs[group]*tau)
    frequency_limit=alpha_p*sc.radius(tau)
    if variant==1:
        frequency_limit*=.5
    merges=0
    for index in range(count):
        left=eligible[index]
        if not fullchecked[left] or gs[left]==0:
            continue
        cursor=left+1
        while cursor<len(gs):
            word_index=cursor//64
            word=bits[left,word_index]&eligible_bits[word_index]
            word&=np.uint64(0xffffffffffffffff)<<np.uint64(cursor%64)
            if word==0:
                cursor=(word_index+1)*64
                continue
            right=word_index*64+_first_bit(word)
            cursor=right+1
            if abs(freq[left]-freq[right])>=frequency_limit:
                continue
            sc._merge(left,right,groups,gV,ginv,gb,gc,gs,gtheta)
            merges+=1
            fullchecked[right]=False
            eligible_bits[right//64]&=~(np.uint64(1)<<np.uint64(right%64))
            
            _refresh_group(right,alpha,bits,radii,gc,gs,gtheta)
            _refresh_group(left,alpha,bits,radii,gc,gs,gtheta)
            freq[left]=gc[left]/(gs[left]*tau)
    return merges


@njit(cache=True, nogil=True)
def _kernel(X,means,noise,choices,users,V,inv,b,counts,Bcounts,hats,groups,gV,ginv,gb,
            gc,gs,gtheta,checked,pivot,pc,q,beta,alpha,alpha_p,variant,start,beta_mode,
            reward_mode,quadratic_bonus,bits,radii,regret_trace,actions):
    n=len(groups)
    fullchecked=np.zeros(n,np.bool_)
    freq=np.zeros(n)
    eligible=np.zeros(n,np.int64)
    regret=0.;prefix_regret=0.;forced=0;splits=0;merges=0
    reward_sum=0.;reward_sq_sum=0.;beta_sum=0.
    for offset in range(len(users)):
        tau=start+offset+1
        sc._reset_phase_if_needed(tau,variant,checked,pivot,pc,gs,gc,gtheta)
        user=users[offset]
        arm,in_prefix,group,selected_beta=sc._select_group_action(
            X[offset],user,tau,q,beta,beta_mode,choices[offset],groups,counts,
            ginv,gtheta,gc,quadratic_bonus)
        if in_prefix:
            forced+=1
        else:
            beta_sum+=selected_beta
        loss=np.max(means[offset])-means[offset,arm]
        regret+=loss
        if regret_trace is not None:
            regret_trace[offset]=regret
        if actions is not None:
            actions[offset]=arm
        if in_prefix:
            prefix_regret+=loss
        reward=observe_reward(means[offset,arm],noise[offset],reward_mode)
        reward_sum+=reward
        reward_sq_sum+=reward*reward
        sc._update_user_and_group_statistics(user,group,X[offset,arm],reward,V,inv,b,
            counts,Bcounts,hats,gV,ginv,gb,gc,gtheta)
        checked[user]=True
        split=sc._split_if_necessary(user,group,tau,alpha,alpha_p,variant,V,b,counts,
            hats,groups,gV,ginv,gb,gc,gs,gtheta,pivot,pc)
        splits+=split
        _refresh_group(group,alpha,bits,radii,gc,gs,gtheta)
        if split:
            _refresh_group(groups[user],alpha,bits,radii,gc,gs,gtheta)
        merges+=_merge_candidates(tau,variant,alpha,alpha_p,bits,radii,fullchecked,
            freq,eligible,checked,groups,gV,ginv,gb,gc,gs,gtheta)
    return regret,prefix_regret,forced,splits,merges,reward_sum,reward_sq_sum,beta_sum


def run_kernel(X,means,noise,choices,users,st,q=0,beta=.5,alpha=1.,alpha_p=2.,
               variant=0,start=0,beta_mode=2,reward_mode=0,quadratic_bonus=0,
               regret_trace=None,actions=None,cache=None):
    if variant not in (0,1):
        raise ValueError('SCLUB cache supports the paper and live SCLUB variants')
    if reward_mode==1:
        validate_probabilities(means)
        if np.any(noise<0.) or np.any(noise>=1.) or not np.all(np.isfinite(noise)):
            raise ValueError('Bernoulli random draws must be finite uniforms in [0,1)')
    if cache is None:
        cache=build_cache(st,alpha)
    elif cache['alpha']!=alpha:
        raise ValueError('rebuild SCLUB cache after changing the parameter threshold')
    values=_kernel(X,means,noise,choices,users,*(st[k] for k in sc.FIELDS),q,beta,
        alpha,alpha_p,variant,start,beta_mode,reward_mode,quadratic_bonus,
        cache['bits'],cache['radius'],regret_trace,actions)
    return dict(zip(('regret','prefix_regret','forced','splits','merges','reward_sum',
                     'reward_sq_sum','beta_sum'),values))
