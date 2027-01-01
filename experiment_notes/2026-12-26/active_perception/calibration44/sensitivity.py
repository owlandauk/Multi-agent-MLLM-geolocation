"""Reallocate the same N/V totals under different paid pilot samples."""
from confirm import *
from stability43 import scoring_table

def evaluate():
    ds='disjoint';b=source(ds)[0];prior_m,_=freeze(ds)
    outputs=[]
    for a in range(4):
        s=state(ds,np.full(len(b.i),a))
        q=rank(ds,s,fuse(opinions(s)))[0]
        outputs.append(hits(ds,q))
    full=np.stack(outputs)
    s=state(ds,prior_m)
    np.testing.assert_array_equal(full[prior_m,b.i],hits(ds,rank(ds,s,fuse(opinions(s)))[0]))
    old=scoring_table(ds)
    refs=load(ds)[3]
    results=[]
    for seed in range(24):
        masks,_=controls42(ds,candidate(ds,seed))
        assert all(budget(k)==CAP[ds] for k in masks.values())
        h={k:full[m,b.i] for k,m in masks.items()}
        h.update(five=refs['five'],eight=refs['eight'],v43=old[masks['plan'],b.i])
        z=bootstrap(h,b.group,['five','eight','v43'])
        results.append([(z[:,:2]>0).all((1,2)).mean(),(z[:,:2]>z[:,2:]).all((1,2)).mean(),
              *[(h['plan']-h[k]).sum() for k in ('v43','myopic','one_adv','simple')]])
    arr=np.array(results)
    print('joint plan and v43 min med max',np.percentile(arr[:,:2],[0,50,100],axis=0))
    print('above80',(arr[:,:2]>.8).sum(0),'wins vs v43 myopic one_adv simple',(arr[:,2:]>0).sum(0),'avg',arr[:,2:].mean(0))
if __name__=='__main__':evaluate()
