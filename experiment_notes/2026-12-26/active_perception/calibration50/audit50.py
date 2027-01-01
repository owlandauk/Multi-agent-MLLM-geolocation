"""Poison private labels, references and all unpurchased responses on the selected path."""
from decoder50 import *
from check import sha,ARCHIVE,LOCK
import robust42

def audit(ds,seed):
    b=source(ds)[0]
    def run():
        cohort.cache_clear()
        robust42.inputs.cache_clear()
        starting_point.cache_clear()
        w=inputs48(ds,seed)
        m,o=replay(b,source(ds)[1],w,PRICES,CAP[ds],chunk=256)
        assert np.all(m[w.pilot]>=2) and budget(m)==CAP[ds]
        return m,o,w.pilot,*output(ds,m,calibration=True)
    ref=run();m=ref[0]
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
        for x,y in zip(ref,run()):np.testing.assert_array_equal(x,y)
    finally:
        for k,x in keep.items():setattr(b,k,x)
        cohort.cache_clear()
        robust42.inputs.cache_clear()
        starting_point.cache_clear()
    t,p,c=table50(ds)
    np.testing.assert_array_equal(t[m,b.i],hits(ds,ref[3]))
    np.testing.assert_array_equal(p[m,b.i],ref[5])
    print(ds,'V50 stages and mixed-branch terminal verified',flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sets:audit(ds,1100)
