"""Diagnostic only. Compare probability estimates without changing deployed calls.
Every image is scored after 1, 2, 3 or 4 other groups of photographers.
A rotation is a fresh replay of the same budget, never extra model inference.
"""
from online import *

def forecast_by_author(b):
    act=actions(b,b.vscore,b.ranks[:,:,0])
    x=act%2==1
    v=act//2
    groups=bins(b,v)
    pilot=upfront(b)
    assert v[pilot].all()
    # Group hashes are already pseudorandom; do not use labels to form folds.
    _,g=np.unique(b.group,return_inverse=True)
    split=np.random.default_rng(20261230).permutation(g.max()+1)[g]%5
    totals=[]
    vp=np.zeros_like(b.p)
    assert len(set(split))==5
    for fold in range(5):
        h=split==fold
        vp[h]=calibrate_v(b,pilot&~h,grouped=False)[h]
    pv=np.stack([scores(y[~pilot],b.z[~pilot]) for y in (b.p,vp)])
    for key in [2,1,5]:
        # A paid V is an input for this image. For skip-V, infer V using
        # only the V pilot responses of other photographers.
        prior=np.where(v,b.avg[6+key],b.avg[key])
        raw=np.where(v,b.stats[b.i,b.z,6+key],(vp*b.stats[:,:,key]).sum(1))
        obs=b.actual[b.i,6*v+key]
        estimates=np.empty((4,len(b.i)))
        for fold in range(5):
            test=x&(split==fold)
            for k in range(1,5):
                known=x&(((fold-split)%5)>0)&(((fold-split)%5)<=k)
                assert not np.intersect1d(g[known],g[test]).size
                pred=np.stack([predict(obs[known],groups,t,known)[test] for t in (prior,raw)])
                estimates[k-1,test]=pred.mean((0,2))
        # Average proper scores per rotation, not the predictions.
        totals.append(np.stack([scores(prior[x],obs[x]),scores(raw[x],obs[x]),
                      np.mean([scores(y[x],obs[x]) for y in estimates],axis=0)]))
    return np.stack(totals),pv

if __name__=='__main__':
    for name in sys.argv[1:] or COHORTS:
        d,p=[np.mean(t,0) for t in zip(*(forecast_by_author(read(name,c)) for c in COMB))]
        print(name,'V',p[:,0].round(4),'X Brier pooled/cond/online')
        print(d[:,:,0].round(5));print('adopt', d[2].round(5))
