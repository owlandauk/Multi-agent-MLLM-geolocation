"""Recompute the equal-five-output control and measure paired changes."""
from preserve49 import *
from check import sha,ARCHIVE,LOCK
def verify(ds):
    obs=observe(ds)
    q=dict(cap(obs))['counts']
    y=load(ds)[3];b=source(ds)[0]
    np.testing.assert_array_equal(y['five'],hits(ds,obs.med))
    # A withheld optional answer, G, B, ground truth, or other-model score
    # should never alter the restricted five-draw decoder.
    original=metadata()
    src='complete' if ds=='disjoint' else ds
    try:
        table=original[src]
        original[src]={k:{'C':r['C'],'id':r['id'],'group':r['group']} for k,r in table.items()}
        history.cache_clear()
        other=dict(cap(observe(ds)))['counts']
        np.testing.assert_array_equal(q,other)
    finally:
        original[src]=table;history.cache_clear()
    h=hits(ds,q)
    z=bootstrap(dict(plan=h,five=y['five'],eight=y['eight']),b.group,['five','eight'],reps=12000)
    print(ds,'control validated','hits',h.sum(0),'win',np.mean((z[:,0]>0).all(1)),
         'joint',np.mean((z>0).all((1,2))), 'CI vs7',np.percentile(z[:,0],[2.5,97.5],axis=0).round(2),
         'vs8',np.percentile(z[:,1],[2.5,97.5],axis=0).round(2),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sets:verify(ds)
