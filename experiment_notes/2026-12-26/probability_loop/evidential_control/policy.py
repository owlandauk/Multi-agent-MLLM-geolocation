"""Prediction only. Arrays contain evidence revealed before each action."""
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class Evidence:
    distance: np.ndarray  # d(A,C_i) for six direct samples
    geo: np.ndarray       # d(A,G)
    city: np.ndarray      # G resolved to a city
    tie: np.ndarray       # hash used only to order exact ties

def opinion(z,valid,shrink=True):
    # Signed spatial support in [-1,1]. Discount evidence strength when ratings disagree.
    count=valid.sum(1)
    avg=(z*valid).sum(1)/np.maximum(count,1)
    std=np.sqrt((((z-avg[:,None])**2)*valid).sum(1)/np.maximum(count,1))
    discount=np.maximum(.3,1-std) if shrink else 1.
    # An SL binomial opinion with prior strength 2 and a neutral base rate.
    strength=count*discount
    weight=strength/(strength+2)
    yes=.5*(1+avg)*weight
    no=.5*(1-avg)*weight
    return np.stack((yes,no,1-weight),axis=1)

def belief(e,mode='full',geometry='linear'):
    valid=e.distance<1.e5
    def support(d):
        if geometry=='linear':return 1.-2*np.minimum(d/20040.,1.)
        if geometry=='coarse':return 2/(1+(d/2500.)**2)-1
        if geometry=='multi':return sum(2/(1+(d/r)**2)-1 for r in (200.,750.,2500.))/3
        raise ValueError(geometry)
    m=opinion(support(e.distance),valid,mode!='no_sl')
    g=opinion(support(e.geo[:,None]),(e.city&(e.geo<1e5))[:,None])
    a,b,u=m.T
    c,d,v=g.T
    conflict=a*d+b*c
    # Yager combination, conflict assigned once to the whole binary frame.
    fused=np.stack((a*c+a*v+u*c,b*d+b*v+u*d,u*v+conflict),axis=1)
    if mode=='no_dst':fused=(m+g)/2
    if mode=='direct':fused=m
    if mode=='dempster':
        fused[:,2]-=conflict
        fused/=1-conflict[:,None]
    assert np.allclose(fused.sum(1),1) and np.min(fused)>-1e-10
    p=fused[:,0]+.5*fused[:,2]
    return p,conflict,fused[:,2]

# H = the anchor region can be refined, versus an incorrect region.
# Assumed response distributions. Columns: confirmed, unresolved, distant.
V_LIKELIHOOD=np.array([[.66,.25,.09],[.04,.36,.60]])
X_LIKELIHOOD=np.array([[.80,.20],[.20,.80]])

def update(p,L):
    assert np.allclose(L.sum(1),1)
    h=p[:,None]*L[0]
    prob=h+(1-p[:,None])*L[1]
    post=h/prob
    assert np.allclose((prob*post).sum(1),p)
    return prob,post

def risk(p,entropy=False):
    if entropy:return -(p*np.log(p)+(1-p)*np.log(1-p))
    return p*(1-p)

def x_value(p,entropy=False):
    # Brier-risk reduction from a second check relative to STOP.
    flat=p.ravel()
    prob,post=update(flat,X_LIKELIHOOD)
    gain=risk(flat,entropy)-(prob*risk(post,entropy)).sum(1)
    assert np.min(gain)>-1e-9
    return gain.reshape(p.shape)

def plan(e,mode='full',geometry='linear',price=.003):
    p,k,u=belief(e,mode,geometry)
    prob,post=update(p,V_LIKELIHOOD)
    ent=mode=='entropy'
    later=np.maximum(0,x_value(post,ent)-price)
    later[:,0]=0
    now=np.maximum(0,x_value(p,ent)-price)
    # A confirmed local refinement has an additional utility of one of five hits
    # when H holds. This is a planning surrogate, not calibrated accuracy.
    bonus=.2*p*V_LIKELIHOOD[0,0]
    gain=risk(p,ent)-(prob*risk(post,ent)).sum(1)+bonus
    q=gain+(prob*later).sum(1)-now
    if mode=='myopic':q=gain
    if mode=='support':q=p
    if mode=='spread':q=-np.minimum(e.distance,20040).mean(1)
    if mode=='open_loop':post=np.broadcast_to(p[:,None],post.shape)
    return q,p,post,k,u

def allocate(score,tie,mask,fraction):
    rows=np.flatnonzero(mask)
    out=np.zeros(len(mask),bool)
    order=np.lexsort((tie[rows],-score[rows]))
    out[rows[order[:round(fraction*len(rows))]]]=True
    return out

def first(e,policy,frac):
    q,p,post,k,u=policy
    return allocate(q,e.tie,np.ones(len(p),bool),frac)

def second(e,policy,called,observation,eligible,frac,mode='full'):
    # No observation from a skipped V is accepted.
    q,p,post,k,u=policy
    assert (observation[~called]==-1).all()
    assert ((observation[called]>=0)&(observation[called]<=2)).all()
    after=p.copy()
    rows=np.flatnonzero(called)
    after[rows]=post[rows,observation[rows]]
    score=x_value(after,mode=='entropy')
    if mode=='support':score=after
    if mode=='spread':score=-q
    return allocate(score,e.tie,eligible,frac),after,score

