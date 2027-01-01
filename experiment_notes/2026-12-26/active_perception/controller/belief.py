"""Candidate support on five binary distance frames; no labels or model fitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace as NS
import numpy as np
from cache43 import geo,RADII

# Bit masks of paid actions. A crop is available only after requesting a region.
N,V,F,P,Z=1,2,4,8,16
NAMES={0:'stop',N:'names',V:'hierarchy',F:'full',P:'plan',Z:'zoom'}
ACTIONS=(N,V,F,P)
def following(a):
    return (0,)+tuple(k for k in (N,V,F) if k!=a)+((Z,) if a==P else ())

def visible(v,p,ids,m):
    """Fixed pool order. Never index a branch that is unavailable on an image."""
    x=v.initial[ids]
    base=p.branches[ids,m&3]
    empty=np.full_like(base,np.nan)
    f=p.full[ids] if m&F else empty
    if m&Z and not m&P:raise ValueError('Zoom requires the hypothesis planner')
    z=p.guided[ids] if m&Z else empty
    return np.concatenate([base[:,None],x,f[:,None],z[:,None]],axis=1)

def support(pool,sl=True,dst=True):
    # The V43 terminal is an incumbent candidate derived from previous replies,
    # never counted as a separate corroborating witness.
    ok=np.isfinite(pool).all(2)
    d=geo(pool[:,:,None],pool[:,None])
    # Six coordinate samples and a repeat of the whole frame share a family.
    # G is a place-name prompt. The selected crop shares the same image.
    families=((list(range(1,7))+[8],1.),([7],1.),([9],.5))
    evidence=[]
    for ids,strength in families:
        dd=d[:,:,ids]
        within=dd[:,ids]
        # An exact repetition cannot inflate evidence weight.
        w=ok[:,ids]*strength/(within<=25).sum(2).clip(1)
        if ids==[9]:
            w*=np.where((d[:,9,1:9]<25).any(1),.5,1.)[:,None]
        count=w.sum(1)[:,None,None]
        yes=((dd[:,:,:,None]<=RADII)*w[:,None,:,None]).sum(2)
        prior=2. if sl else 0.
        den=(count+prior).clip(1.e-10)
        b=yes/den;dis=(count-yes)/den
        evidence.append((b,dis,1-b-dis,count>0))
    if dst:
        # Multi-source Yager rule: transfer all conflict to the unknown mass once.
        support_possible=np.ones_like(evidence[0][0])
        reject_possible=support_possible.copy();vacuous=support_possible.copy()
        for b,dis,u,_ in evidence:
            support_possible*=1-dis
            reject_possible*=1-b
            vacuous*=u
        yes=support_possible-vacuous
        no=reject_possible-vacuous
        conflict=np.maximum(0,1-yes-no-vacuous)
        score=yes+.5*(vacuous+conflict)
    else:
        active=sum(a.astype(float) for _,_,_,a in evidence)
        score=.5+sum(.5*(b-dis) for b,dis,_,_ in evidence)/active.clip(1)
        conflict=np.zeros_like(score)
    return np.where(ok[:,:,None],score,-np.inf),conflict

def terminal(pool,sl=True,dst=True,verify=True):
    scores,conflict=support(pool,sl,dst)
    u=scores.mean(2)
    best=u.argmax(1)
    i=np.arange(len(pool))
    # Preserve the frozen terminal unless a purchased read brings new support.
    # Limit changes that would destroy well-supported coarse consensus.
    accept=(best!=0)&(u[i,best]>u[:,0]+.025)&np.isfinite(pool[:,8:]).all(2).any(1)
    accept&=(scores[i,best,3:]>=scores[:,0,3:]-.025).all(1)
    if verify and accept.any():
        # A paid read has to change the relative evidence, not just enable
        # rescoring old hypotheses. For a novel site require another witness.
        before=pool.copy()
        before[:,8:]=np.nan
        prior=support(before,sl,dst)[0].mean(2)
        old=np.where(best<8,best,0)
        improves=(u[i,best]-u[:,0])>(prior[i,old]-prior[:,0]+1.e-9)
        witness=(geo(pool[i,best,None],pool[:,1:8])<=200).any(1)
        accept&=improves&witness
    k=np.where(accept,best,0)
    return NS(pos=pool[i,k],selected=k,score=u,conflict=conflict.mean(2),radii=scores)

def outcome(v,p,a,ids):
    if a==P:return p.cue[ids]
    old=p.branches[ids,0]
    q=p.full[ids] if a==F else p.branches[ids,a]
    return np.searchsorted([.01,25,200,750],geo(old,q)).clip(0,4)

def context(v,p):
    y=p.branches[:,0]
    d=geo(v.initial,y[:,None])
    level=np.searchsorted([1,4],(d[:,:6]<=200).sum(1))
    coarse=level+3*(d[:,6]<=200)
    fine=2*coarse+((d[:,:6]<=25).sum(1)>=3)
    return np.column_stack([coarse,fine,2*fine+(d[:,6]>2500)])
