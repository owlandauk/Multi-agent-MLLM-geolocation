"""Evaluation-only, including all paid path outcomes, reference models and labels."""
from v46 import *
from validate46 import paths,outcomes,outcome,static,take
def inspect(ds,seed=None):
    tab=outcome(ds);b=source(ds)[0];masks=paths(ds,seed,plan)
    masks['nogain']=solve(ds,plan(ds,seed,depth_model='none'))
    h=outcomes(ds,masks,tab)
    # Frozen C11 terminal on the original ranking truncated to the V43 budget.
    # Reference C11 uses a larger V cap and is shown separately.
    n,v=CAP[ds]
    assert b.paid.sum()==n
    matched=2*take(b.q[3],b.i>=0,b.tie,v)+b.paid
    assert budget(matched)==CAP[ds]
    h['C11cap']=tab['C11'][matched,b.i]
    h['C11full']=tab['C11'][2*b.v+b.paid,b.i]
    refs=load(ds)[3]
    assert np.array_equal(h['C11full'],refs['c11'])
    h.update(five=refs['five'],eight=refs['eight'])
    keys=['five','eight','v43','v44','v45','myopic','one_adv','static','simple','tight','random','C11matched','C11cap','C11full','nogain','01plan','10plan','00plan']
    z=bootstrap(h,b.group,keys,reps=40000 if ds=='disjoint' else 4000)
    print(ds,'V46',h['plan'].sum(0),'joint',(z[:,:2]>0).all((1,2)).mean(),'N,V',budget(masks['plan']),'s',round(cost(masks['plan']),3),
          'old price',round(cost(2*b.v+b.paid),3),'Oracle',tab['oracle'][masks['plan'],b.i].sum(0),flush=True)
    for j,k in enumerate(keys):
        diff=h['plan']-h[k]
        print(k,diff.sum(0),np.percentile(z[:,j].sum(1),[2.5,97.5]).round(1),'200',np.percentile(z[:,j,2],[2.5,97.5]).round(1),flush=True)
if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):inspect(ds)
