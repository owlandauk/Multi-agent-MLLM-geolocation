"""Poison the target outcomes, unobserved names, and all nonpilot address replies."""
from validate53 import *

def verify(ds):
    b=source(ds)[0];seed=1750
    w=inputs48(ds,seed);original,_,_,probs=masks53(ds,seed);m=original['plan']
    pilot=w.pilot;n=(m&1)>0
    keep={k:getattr(b,k) for k in ('P','D','spec','text','conf','gt','med','hit','ref','seven','H','co','street')}
    try:
        for key,x in keep.items():setattr(b,key,x.copy())
        b.gt[:]=np.nan
        for key in ('med','hit','ref','seven'):getattr(b,key)[:]=0
        b.conf[~pilot]=0;b.street[~pilot]=False;b.H[~pilot]=0
        for sel,j in [(~pilot,7),(~n,slice(9,None)),(b.i>=0,8)]:
            b.P[sel,j]=0.
            b.co[sel,j]=0
            b.D[sel,j,:]=0.
            b.D[sel,:,j]=0.
            b.spec[sel,j]=~b.spec[sel,j]
            b.text[sel,j]=~b.text[sel,j]
        for cache in [cohort,predict52,bins52]:cache.cache_clear()
        t=inputs48(ds,seed)
        np.testing.assert_array_equal(t.pilot,pilot)
        np.testing.assert_array_equal(t.tables.two,w.tables.two)
        other,_,_,p=masks53(ds,seed)
        np.testing.assert_array_equal(other['plan'],m)
        np.testing.assert_array_equal(p,probs)
    finally:
        for key,x in keep.items():setattr(b,key,x)
        for cache in [cohort,predict52,bins52]:cache.cache_clear()
    np.testing.assert_array_equal(hits(ds,output(ds,m)[0]),table50(ds)[0][m,b.i])
    assert np.all(m[pilot]>=2) and budget(m)==quotas(ds,K)
    print(ds,'mask, cost and mixed branch OK',budget(m),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sets:verify(ds)
