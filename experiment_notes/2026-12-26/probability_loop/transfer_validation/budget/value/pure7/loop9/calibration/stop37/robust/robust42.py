"""Conservative two-step planning on 7B predictions, fixed N,V caps."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace as NS
from functools import lru_cache
import numpy as np
from blend_bellman import (hybrid_world, augment, source, controls, values, sets,
                           priors, cost, buy, replay, rule, budget, score, backup)
from candidate_stop37 import initial, feature, after_v, event_n,utility
from stability_bellman import bootstrap
from v37_data import load,geo,immediate,F37

CAP=dict(zip(sets,[(286,1827),(975,1977),(3635,10081),(314,780)]))
PRICES=.014*np.array([4.412/14.1054,1.])

def ablate(b,p,sl,dst):
    # Same prior and fixed observation world, toggle only the online opinion operators.
    x=initial(b)
    f=utility(x,p)
    def adjustment(sl,dst):
        conf,conflict,_,_=feature(x,sl,dst)
        regional=conflict[:,None]*np.array([0,0,.1,.5,.5,.25,.1,0])
        risk=(conf*(1-.5*f.near))[:,None]*np.array([0,0,0,0,.5,.25,1,1])
        return .25*(p*(regional-risk)).sum(1)
    f.local+=adjustment(sl,dst)-adjustment(True,True)
    f.simple=immediate(x,sl,dst)
    return f

@lru_cache(maxsize=4)
def inputs(ds,seed=None,sl=True,dst=True):
    b=source(ds)[0]
    f=controls(ds) if sl and dst else ablate(b,priors(ds)[0],sl,dst)
    fraction,seed=seed if isinstance(seed,tuple) else (.05,seed)
    order=np.zeros(len(b.i)) if seed is None else np.random.default_rng(seed).random(len(b.i))
    pilot=buy(b,order,round(fraction*len(b.i))) if fraction else np.zeros(len(b.i),bool)
    pre,post=values(b,f,priors(ds)[1],pilot)
    return f,pilot,pre,np.column_stack([post,pre])

@lru_cache(None)
def world42(ds):
    return hybrid_world(ds)

def table42(ds,ids,seed=None,sl=True,dst=True):
    w=world42(ds)
    f,pilot,pre,post=inputs(ds,seed,sl,dst)
    return augment(w.law[w.index[ids]],f,pre,post,ids,.5,.5,.5)

def lower(x,p,eps):
    """Epsilon-contaminated expectation. Adversary puts mass on a supported bad reply."""
    mean=(x*p).sum(-1)
    if isinstance(eps,tuple):
        # Mixture with the lowest alpha mass of returns. Split boundary atoms.
        eps,alpha=eps
        idx=np.argsort(x,axis=-1)
        prob=np.take_along_axis(p,idx,-1)
        w=np.minimum(prob,np.maximum(0,alpha-(np.cumsum(prob,axis=-1)-prob)))
        tail=(w*np.take_along_axis(x,idx,-1)).sum(-1)/alpha
        return mean+eps*(tail-mean)
    if not eps:return mean
    tail=np.where(p>1e-5,x,np.inf).min(-1)
    return mean+eps*(np.minimum(tail,mean)-mean)

def robust(table,prices,eps=.1,shared=.5,shrink=1.,stress=0.):
    # Work in increments from the frozen baseline. Negative increments retain full weight.
    p=table[...,0]
    q=table[...,1:]/p[...,None].clip(1.e-30)
    d=q-q[...,0:1]
    d=np.where(d>0,d*shrink,d)
    # N repeats a mode, V repeats a mode, or a single hypothesis explains both.
    # Shared-failure scenario: suppress upside, keep harmful revisions.
    if shared:
        cn=np.array([1.,.75,.9,.25,.5,.5,.25,0.])[:,None]
        cv=np.array([.25,.25,1.,.75,.9,.5,.25,.25])[None,:]
        same=np.array([[a in (0,1,2) and b in (2,3,4) and
                        (a==0 or b==2 or b==a+2) for b in range(8)] for a in range(8)])
        for k,risk in [(1,cn),(2,cv),(3,np.maximum(same,(cn+cv)/2))]:
            d[...,k]-=shared*risk*np.maximum(d[...,k],0.)
    one=np.zeros((len(p),2));two=one.copy();later={};first={}
    for a in (1,2):
        prob=p if a==1 else p.transpose(0,2,1)
        gain=d[...,a] if a==1 else d[...,a].transpose(0,2,1)
        both=d[...,3] if a==1 else d[...,3].transpose(0,2,1)
        pi=prob.sum(2)
        cond=prob/pi[...,None].clip(1.e-30)
        step=lower(gain,cond,eps)
        first[a]=step
        extra=lower(both-gain,cond,eps)
        # Second purchase receives an additional common-mode haircut.
        extra-=stress*np.maximum(extra,0)
        later[a]=extra-prices[2-a]
        one[:,a-1]=lower(step,pi,eps)-prices[a-1]
        two[:,a-1]=lower(step+np.maximum(0,later[a]),pi,eps)-prices[a-1]
    return NS(one=one,two=two,later=later,first=first)

def build(ds,seed=None,price=PRICES,sl=True,dst=True,**kw):
    b=source(ds)[0]
    f,pilot,_,_=inputs(ds,seed,sl,dst)
    groups=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        groups.append(robust(table42(ds,ids,seed,sl,dst),price,**kw))
    stats=NS(one=np.vstack([g.one for g in groups]),two=np.vstack([g.two for g in groups]),
             first={a:np.vstack([g.first[a] for g in groups]) for a in (1,2)},
             later={a:np.vstack([g.later[a] for g in groups]) for a in (1,2)})
    return NS(tables=stats,index=b.i,events='reply',pilot=pilot)

def allocate(ds,c,chunk=256,cap=None):
    b,p=source(ds)
    cap=cap or CAP[ds]
    m,o=replay(b,p,c,PRICES,cap,depth=2,chunk=chunk)
    r,_=replay(b,p,c,PRICES,cap,depth=1,chunk=chunk)
    arms=dict(plan=m,myopic=r,simple=rule(ds,cap),tight=rule(ds,cap,True))
    assert all(budget(k)==cap for k in arms.values())
    return arms,o

def predicted(b,c,m,o,prices=PRICES):
    bought=o!=0
    y=np.zeros(len(m))
    y[bought]=c.tables.one[b.i[bought],o[bought]-1]+prices[o[bought]-1]
    for a,read in [(1,event_n),(2,after_v)]:
        both=(m==3)&(o==a)
        y[both]+=c.tables.later[a][b.i[both],read(b,both)[both]]+prices[2-a]
    return y

def trial(ds,**kw):
    b=source(ds)[0]
    c=build(ds,**kw)
    arms,o=allocate(ds,c)
    exp=predicted(b,c,arms['plan'],o).mean()
    y=score(ds,arms)
    return np.stack([(y['plan']-y[k]).sum(0) for k in ['myopic','simple','tight','eight','stop']]),exp

if __name__=='__main__':
    for eps,shared,shrink in [(0,0,1),(.1,0,1),(0,.5,1),(.1,.5,1),(.25,.5,1),(.1,.5,.5),(.1,.25,.5),(.05,.25,.75)]:
        z,ex=map(np.stack,zip(*(trial(ds,eps=eps,shared=shared,shrink=shrink) for ds in sets)))
        print(eps,shared,shrink,'my',z[:,0].sum(1),'simp',z[:,1].sum(1),'dis8',z[3,3],'pred',ex.round(4),'real',np.round(z[:,4].sum(1)/np.array([2997,4536,21423,1660])/5,4),flush=True)
