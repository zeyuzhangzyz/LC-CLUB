from __future__ import annotations
import numpy as np
from numba import njit

@njit(cache=True)
def repo_beta(count, t, d):
    return np.sqrt(d*np.log1p(count/d)+4.*np.log(max(1,t))+np.log(2.))+1.

@njit(cache=True)
def stable_argmax(scores):
    
    best = np.max(scores)
    tolerance = 1e-12 * max(1., abs(best))
    for arm in range(len(scores)):
        if scores[arm] >= best - tolerance:
            return arm
    return 0

@njit(cache=True)
def observe_reward(mean, draw, mode):
    
    
    if mode==1:
        return 1. if draw<mean else 0.
    if mode==2:
        # Centred binary feedback: a thumbs-up with probability 1/2 + mean, reported as +-1/2.
        return (1. if draw<mean+.5 else 0.)-.5
    return mean+draw

def validate_probabilities(means):
    means=np.asarray(means)
    if not np.all(np.isfinite(means)) or np.any(means<0.) or np.any(means>1.):
        raise ValueError('Bernoulli means must be finite and in [0,1]; no clipping is performed')

def lift_menus(X):
    X=np.asarray(X,dtype=np.float64)
    if X.shape[-1]!=10 or not np.allclose(X[...,0],np.sqrt(.1)):
        raise ValueError('Expected H2/A4/B4 features with constant first H coordinate')
    out=X.copy()
    out[...,0]=1./np.sqrt(2.)
    out[...,1:]/=np.sqrt(1.8)
    return out

def lift_parameters(theta):
    theta=np.asarray(theta,dtype=np.float64)
    if theta.shape[-1]!=10: raise ValueError('Expected ten-dimensional parameters')
    out=theta.copy()
    out[...,0]=1./np.sqrt(2.)
    out[...,1:]*=np.sqrt(1.8)
    if np.any(np.linalg.norm(out,axis=-1)>1.+1e-12):
        raise ValueError('Lifted parameter violates the norm <= 1 bound')
    return out
