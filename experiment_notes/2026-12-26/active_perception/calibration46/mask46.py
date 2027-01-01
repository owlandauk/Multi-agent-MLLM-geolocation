"""Poison evaluator-only fields and all replies outside the purchased path."""
from v46 import *
from factor46 import decode
import robust42
def audit(ds,seed):
    b=source(ds)[0]
    def run():
        cohort.cache_clear()
        robust42.inputs.cache_clear()
        w=plan(ds,seed)
        m,o=replay(b,source(ds)[1],w,PRICES,CAP[ds],chunk=256)
        assert np.all(m[w.pilot]>=2) and budget(m)==CAP[ds]
        return m,o,w.pilot,*decode(ds,m,1,1)
    reference=run()
    m=reference[0]
    keep={k:getattr(b,k) for k in 'P D text conf spec street H co gt med hit ref seven'.split()}
    try:
        for k,x in keep.items():setattr(b,k,x.copy())
        b.gt[:]=np.nan
        for k in ['hit','med','ref','seven']:getattr(b,k)[:]=0
        b.street[m<2]=False;b.H[m<2]=0;b.conf[m<2]=0
        for sel,j in [(m<2,7),(m%2==0,slice(9,None))]:
            b.P[sel,j]=0.
            b.co[sel,j]=0
            b.D[sel,j,:]=0.
            b.D[sel,:,j]=0.
            b.spec[sel,j]=~b.spec[sel,j]
            b.text[sel,j]=~b.text[sel,j]
        for x,y in zip(reference,run()):np.testing.assert_array_equal(x,y)
    finally:
        for k,x in keep.items():setattr(b,k,x)
        cohort.cache_clear()
        robust42.inputs.cache_clear()
    print(ds,'V46 pilot, purchases, order, positions and confidence unchanged',flush=True)
if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):audit(ds,600)
