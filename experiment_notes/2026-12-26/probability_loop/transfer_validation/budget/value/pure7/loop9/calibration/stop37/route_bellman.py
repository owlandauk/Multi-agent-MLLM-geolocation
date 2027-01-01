"""Pay before revealing. Exact per-image backup, approximate shared budget allocation."""
from functools import lru_cache
import numpy as np
from spatial_world import source,world,sets,symbols,initial
from batch_bellman import backup
from candidate_stop37 import (buy, utility, priors, after_v, cost, load, evaluation2)
from v37_data import take

def replay(b,pos,w,prices,cap,depth=2,allow_stop=False,chunk=128):
    # Reconsider the alternative if its quota is exhausted. No second-query
    # priorities are computed from real responses before first purchase.
    out=backup(w.law,prices) if not hasattr(w,'tables') else w.tables
    first=(out.two if depth==2 else out.one)[w.index]
    alone=out.one[w.index]
    mask=np.zeros(len(b.i),int)
    pending=np.zeros(len(b.i))
    remaining=np.array(cap,int)
    order=np.zeros_like(mask)
    if hasattr(w,'pilot'):
        pilot=w.pilot
        remaining[1]-=pilot.sum()
        assert remaining[1]>=0
        mask[pilot]=order[pilot]=2
        z=symbols(b,pos,2,pilot,w.events)
        pending[pilot]=out.later[2][w.index[pilot],z[pilot]]
    while remaining.sum():
        value=(first if remaining.min()>0 else alone).copy()
        value[mask!=0]=-np.inf
        for a in (1,2):
            value[mask==a,2-a]=pending[mask==a]
        value[:,remaining==0]=-np.inf
        act=value.argmax(1)
        gain=value[b.i,act]
        live=gain>0 if allow_stop else np.isfinite(gain)
        if not live.any():break
        pool=np.flatnonzero(live)
        ranked=pool[np.lexsort((b.tie[pool],-gain[pool]))][:chunk]
        for j in (0,1):
            ids=ranked[act[ranked]==j][:remaining[j]]
            if not len(ids):continue
            a=j+1
            new=ids[mask[ids]==0]
            assert ((mask[ids]&a)==0).all()
            remaining[j]-=len(ids)
            mask[ids]|=a
            order[new]=a
            if len(new):
                paid=np.zeros(len(b.i),bool)
                paid[new]=True
                z=symbols(b,pos,a,paid,w.events)
                pending[new]=out.later[a][w.index[new],z[new]]
    assert allow_stop or not remaining.any()
    return mask,order

@lru_cache(None)
def controls(ds):
    b=source(ds)[0]
    f=utility(initial(b),priors(ds)[0])
    return f

def rule(ds,cap,tight=False):
    b=source(ds)[0]
    f=controls(ds)
    v=buy(b,f.loc if tight else f.simple,cap[1])
    q=f.n0.copy()
    q[v]=f.nn[b.i[v],after_v(b,v)[v]]
    n=buy(b,q,cap[0])
    return 2*v+n

def budget(m):
    return int(sum(m%2)),int(sum(m>=2))

def run(ds,w,frac=.4,price=.007,adaptive=False,nfrac=1.,chunk=128):
    b,pos=source(ds)
    cap=(round(b.nlim*nfrac),round(len(b.i)*frac))
    prices=np.array([4.412/14.1054,1.])*price
    m,order=replay(b,pos,w,prices,cap,allow_stop=adaptive,chunk=chunk)
    cap=budget(m)
    myopic,_=replay(b,pos,w,prices,cap,depth=1,chunk=chunk)
    arms=dict(plan=m,myopic=myopic,simple=rule(ds,cap),tight=rule(ds,cap,True))
    assert all(budget(k)==cap for k in arms.values())
    return arms,order

def score(ds,arms):
    b,t,h,ref=load(ds)
    y={key:h[m,b.i] for key,m in arms.items()}
    y.update({k if k!='simple' else 'simple_old':v for k,v in ref.items()})
    y['stop']=h[0]
    return y

def summary(ds,w,**kwargs):
    a,o=run(ds,w,**kwargs)
    y=score(ds,a)
    m=a['plan']
    print(ds,'n/v',budget(m),'both N,V first',np.bincount(o[m==3],minlength=3)[1:],'cost',round(cost(m),2),
          'different',sum(m!=a['myopic']))
    for k in ['myopic','simple','tight','eight','five','full','stop']:
        print(k,(y['plan']-y[k]).sum(0))
if __name__=='__main__':
    for ds in sets:
        w=world(ds)
        for adaptive in (False,True):summary(ds,w,adaptive=adaptive)
