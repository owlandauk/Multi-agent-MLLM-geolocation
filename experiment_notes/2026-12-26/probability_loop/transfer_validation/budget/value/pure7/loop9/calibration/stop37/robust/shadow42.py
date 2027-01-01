"""Use label-free scarcity prices instead of treating fixed quotas as free options."""
from robust42 import *

def prices42(ds,c):
    b=source(ds)[0]
    v=c.tables.one[~c.pilot]+PRICES
    cap=np.array(CAP[ds])-[0,c.pilot.sum()]
    return np.array([np.sort(v[:,j])[-count] for j,count in enumerate(cap)]).clip(0)

def reprice(c,prices,scale=1.,method='advantage',eps=.1):
    p=c.p
    s=c.tables
    one=s.one+PRICES-prices
    two=one.copy()
    later={}
    for a in (1,2):
        later[a]=s.later[a]+PRICES[2-a]-prices[2-a]
        bonus=np.maximum(0,later[a])
        second=lower(c.first[a]+bonus,p[a],eps)-prices[a-1]
        outside=np.maximum(one[:,2-a],0) if method=='advantage' else 0
        two[:,a-1]+=scale*(second-one[:,a-1]-outside)
    return NS(tables=NS(one=one,two=two,later=later),index=c.index,prices=prices,events='reply',pilot=c.pilot)

def stack(ds,seed=None,eps=.1,shared=.5,shrink=.5,sl=True,dst=True,stress=0.):
    b=source(ds)[0]
    c=build(ds,seed=seed,eps=eps,shared=shared,shrink=shrink,sl=sl,dst=dst,stress=stress)
    w=world42(ds)
    mass=w.law[...,0]
    c.p={a:mass.sum(3-a)[w.index] for a in (1,2)}
    c.first=c.tables.first
    return c

if __name__=='__main__':
    for ds in sets:
        c=stack(ds)
        prices=prices42(ds,c)
        print(ds,prices)
        for tag,p in [('half',PRICES*.5),('shadow',prices),('light',prices*.5),('zero',prices*0)]:
            for method in ['full','advantage']:
                a,o=allocate(ds,reprice(c,p,method=method))
                y=score(ds,a)
                print(tag,method,sum(a['plan']!=a['myopic']),(y['plan']-y['myopic']).sum(0),(y['plan']-y['simple']).sum(),(y['plan']-y['eight']).sum(0),flush=True)
