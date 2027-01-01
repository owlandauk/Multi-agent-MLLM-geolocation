"""Isolate the information in a first response from the value of always querying twice."""
from opportunities50 import *
from decoder50 import table50
def scores(ds,w):
    n,v=w.tables.one.T
    z=w.tables.later[1]
    h=w.first[1];p=w.p[1]
    adv=n-np.maximum(v,0)
    # Marginal value of a standalone V; the pilot has already consumed its slots.
    cap=CAP[ds][1]-w.pilot.sum()
    price=np.partition(v[~w.pilot],-cap)[-cap]
    yield 'adv',adv
    yield 'myopic',n
    yield 'prior',w.tables.two[:,0]
    for name,l in [('quota',price),('zero',0.)]:
        before=(v>l)
        switch=((z>l)!=before[:,None])
        regret=np.maximum(0,z-l)-(z-l)*before[:,None]
        assert np.all(regret>=0)
        # Compare to committing the standalone V rule without observing N.
        bonus=lower(h+regret,p,.1)-lower(h,p,.1)
        yield name+'_regret',adv+bonus
        likelihood=(switch*p).sum(1)
        yield name+'_switch',adv+(w.tables.two[:,0]-adv)*likelihood
        # A query already justified without the new evidence earns no
        # information credit for a repeat; only positive surprises are rewarded.
        extra=np.where(before[:,None],0.,np.maximum(z-l,0))
        yield name+'_new',adv+lower(h+extra,p,.1)-lower(h,p,.1)
def explore(ds):
    b=source(ds)[0];w=inputs48(ds);t=table50(ds)[0]
    m={k:control(ds,w,q,w.tables.later[1]) for k,q in scores(ds,w)}
    h={k:t[q,b.i] for k,q in m.items()}
    for k in m:
        d=h[k]-h['adv']
        print(ds,k,'swaps',sum(m[k]!=m['adv']),'net vs adv',d.sum(0),d.sum(),'vs prior',(h[k]-h['prior']).sum(),flush=True)
if __name__=='__main__':
    for ds in sets:explore(ds)
