"""Empirical spatial worlds from other cohorts' unlabeled 7B answers only.

A world contains four possible V37 terminal coordinates and a hypothetical truth
drawn from a prompt-family mixture. Integrate location analytically at all five
radii. The batch solver needs only mass and its first utility moment per symbol.
"""
from functools import lru_cache
from types import SimpleNamespace as NS
import numpy as np
from candidate_stop37 import initial, feature, context, event_n, after_v
from v37_data import (cohort7, F37, access37, visible, points37, lookup15, geo, sets)
from belief_planner import scale_utility

LOCK='ccc3822e91c6d8268bb7628864ae8492cfabcc4c8cda4043fc0b4dee333af8dd'
N,V=1,2
@lru_cache(None)
def source(ds):
    b=cohort7(ds)
    with np.load(F37/ds/'arms.npz') as z:
        assert str(z['model'])==LOCK
        t=z['t111']
    off=np.zeros_like(b.i,bool)
    points=points37(b,lookup15(ds,b),access37(ds,b,visible(b,off,off)).places)
    for m in range(4):
        k=t[m]
        assert not np.any((k==8)|((k==7)&(m<2))|((k>=9)&(k<14)&(m%2==0)))
    return b,points[b.i,t].transpose(1,0,2)

def features(x):
    d=x.D[x.i,x.a,:6]
    common=context(x)
    micro=(d<=1).sum(1)
    consensus=np.searchsorted([1,3,5],micro)
    return np.column_stack([common[:,:3],common[:,2]*4+consensus,common[:,3]*4+consensus])

def symbols(b,pos,action,mask,events):
    # Only requested coordinates/answers are exposed. A zero symbol also covers
    # a paid response which would leave the terminal unchanged.
    raw=event_n(b,mask) if action==N else after_v(b,mask)
    if events=='reply':
        return raw
    delta=geo(pos[mask,0],pos[mask,action])
    band=np.searchsorted([.01,1,25,200,750,2500],delta)
    if events=='move':
        out=np.full(len(mask),-1)
        out[mask]=band
        return out
    raise ValueError(events)

def spatial(b, certainty=1., duplicate=True, outside=.05):
    # Finite mixture over 6 initial coordinate predictions, G, V and five N replies.
    # Treat a repeated family as one sensor; absolute country centroids are weak.
    valid=np.isfinite(b.P[:,:,0])
    strength=np.where(b.spec,1.,.15)
    strength[:,:6]=1.
    strength[:,8]=0.
    w=valid*strength
    if duplicate:
        w[:,:6]/=valid[:,:6].sum(1,keepdims=True).clip(1)
        w[:,9:]/=valid[:,9:].sum(1,keepdims=True).clip(1)
    w[:,7]*=certainty
    norm=w.sum(1,keepdims=True).clip(1e-12)
    return (1-outside)*w/norm

@lru_cache(None)
def cases(ds,events,certainty,duplicate,kind):
    b,pos=source(ds)
    everything=b.i>=0
    z=symbols(b,pos,N,everything,events)*8+symbols(b,pos,V,everything,events)
    dist=geo(pos[:,:,None],b.P[:,None])
    # A missing answer never supplies evidence. Its distance is outside every radius.
    score=scale_utility(np.nan_to_num(dist,nan=1e6).reshape(-1,14)).reshape(dist.shape)
    w=spatial(b,certainty,duplicate)
    if kind=='agreement':
        support=((b.D<=750)*w[:,None]).sum(2)
        w*=.2+support
        w=.95*w/w.sum(1,keepdims=True).clip(1e-12)
    if kind=='debiased':
        # Smooth exact self-votes for centroids; street answers are more precise.
        scale=np.where(b.spec,15.,300.)
        scale[:,:6]=25.
        scale[:,7]=np.where(b.street,1.,scale[:,7])
        score=sum(1/(1+(dist/r)**2+(scale[:,None]/r)**2) for r in (1,25,200,750,2500))/5
        score=np.nan_to_num(score)
    if kind in ('blur','precision','uncertain','strict','consensus','street'):
        from spatial_precision import resolved
        values=resolved(b,w,dist,kind)
    else:
        values=(score*w[:,None]).sum(2)
    return features(initial(b)),z,values,b.group,b.tie

def reference(ds,events='move',certainty=1.,duplicate=True,kind='mixture'):
    # No target optional response is used in the prior. Block every author and ID
    # in the entire YFCC26k cohort even for the separate disjoint sensitivity check.
    target='complete' if ds=='disjoint' else ds
    hist=[cases(k,events,certainty,duplicate,kind) for k in sets[:3] if k!=target]
    feat,symbol,u,g,tie=map(np.concatenate,zip(*hist))
    blocked=cohort7(target)
    keep=~(np.isin(g,blocked.group)|np.isin(tie,blocked.tie))
    assert not np.intersect1d(g[keep],blocked.group).size
    return feat[keep],symbol[keep],u[keep]

def world(ds,events='move',certainty=1.,duplicate=True,kind='mixture',strength=24):
    feat,z,u=reference(ds,events,certainty,duplicate,kind)
    query=features(initial(cohort7(ds)))
    unique,index=np.unique(query,axis=0,return_inverse=True)
    index=index.ravel()
    y=np.column_stack([np.ones(len(z)),u])
    def counts(col,size):
        c=np.zeros((size,64,5))
        np.add.at(c,(col,z),y)
        return c
    law=counts(np.zeros_like(z),1)/len(z)
    for col,test in zip(feat.T,unique.T):
        c=counts(col,max(col.max(),test.max())+1)[test]
        law=(c+strength*law)/(c[:,:,0].sum(1)[:,None,None]+strength)
    # Tiny prior support for unobserved combinations. No effect on relative utility.
    law[:,:,0]+=1e-12
    law/=law[:,:,0].sum(1)[:,None,None]
    return NS(law=law.reshape(-1,8,8,5),index=index,events=events)
