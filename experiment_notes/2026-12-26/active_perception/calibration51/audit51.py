"""Audit the V50 decoder with a 25% cut to the address quota, at one unseen pilot seed."""
from frontier51 import *
from paired50 import sha,ARCHIVE,LOCK
def verify(ds):
    b=source(ds)[0];seed=1500
    w=inputs48(ds,seed);k=(100,75)
    # Verify both the purchase boundary and the evaluation counterfactual cache.
    masks=route(ds,w,k);m=masks['plan'];n=(m&1)>0;pilot=w.pilot
    keep={k:getattr(b,k) for k in ('P','D','spec','text','conf','gt','med','hit','ref','seven','H','co','street')}
    try:
        for key,x in keep.items():setattr(b,key,x.copy())
        b.gt[:]=np.nan
        for key in ('med','hit','ref','seven'):getattr(b,key)[:]=0
        b.conf[~pilot]=0;b.street[~pilot]=False;b.H[~pilot]=0
        for sel,j in [(~pilot,7),(~n,slice(9,None))]:
            b.P[sel,j]=0.
            b.co[sel,j]=0
            b.D[sel,j,:]=0.
            b.D[sel,:,j]=0.
            b.spec[sel,j]=~b.spec[sel,j]
            b.text[sel,j]=~b.text[sel,j]
        cohort.cache_clear()
        t=inputs48(ds,seed)
        np.testing.assert_array_equal(t.pilot,pilot)
        np.testing.assert_array_equal(t.tables.two,w.tables.two)
        np.testing.assert_array_equal(program(ds,t,t.tables.two[:,0],quotas(ds,k)),m)
    finally:
        for key,x in keep.items():setattr(b,key,x)
        cohort.cache_clear()
    np.testing.assert_array_equal(hits(ds,output(ds,m)[0]),table50(ds)[0][m,b.i])
    assert np.all(m[pilot]>=2) and all(budget(t)==quotas(ds,k) for t in masks.values())
    print(ds,'mask, cost and mixed branch OK',budget(m),'s',round(cost(m),3),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sets:verify(ds)
