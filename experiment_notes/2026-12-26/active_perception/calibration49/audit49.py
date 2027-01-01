"""Online invariants for the split-symbol Bellman policy."""
from split49 import *
from check import sha,ARCHIVE,LOCK
import robust42

def audit(ds,seed):
    b,p=source(ds)
    def run():
        cohort.cache_clear()
        robust42.inputs.cache_clear()
        law49.cache_clear()
        w=inputs48(ds,seed)
        q,later=backup49(ds,w)
        m=route(ds,w,q,later)
        return w.pilot,q,m
    pilot,q,m=run()
    n=(m%2==1)
    keep={k:getattr(b,k) for k in 'P D text conf spec street H co gt med hit ref seven'.split()}
    try:
        for k,x in keep.items():setattr(b,k,x.copy())
        b.gt[:]=np.nan
        for k in ['hit','med','ref','seven']:getattr(b,k)[:]=0
        # The controller never sees even paid V replies outside the pilot.
        b.street[~pilot]=False;b.H[~pilot]=0;b.conf[~pilot]=0
        def corrupt(sel,j):
            b.P[sel,j]=0.
            b.co[sel,j]=0
            b.D[sel,j,:]=0.
            b.D[sel,:,j]=0.
            b.spec[sel,j]=~b.spec[sel,j]
            b.text[sel,j]=~b.text[sel,j]
        corrupt(~pilot,7)
        corrupt(~n,slice(9,None))
        for x,y in zip((pilot,q,m),run()):np.testing.assert_array_equal(x,y)
        # Replacing even the N replies subsequently paid for may influence V
        # selection, but may never alter the first-stage ranking or purchases.
        corrupt(n,slice(9,None))
        v0,q0,m0=run()
        np.testing.assert_array_equal(q0,q)
        np.testing.assert_array_equal(v0,pilot)
        np.testing.assert_array_equal(m0%2,m%2)
    finally:
        for k,x in keep.items():setattr(b,k,x)
        cohort.cache_clear()
        robust42.inputs.cache_clear()
        law49.cache_clear()
    np.testing.assert_array_equal(evaluation(ds)[0][m,b.i],hits(ds,paid_decode(ds,m)))
    print(ds,'mask and stage invariance OK, V decisions responding to changed N',sum(m!=m0),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sets:audit(ds,900)
