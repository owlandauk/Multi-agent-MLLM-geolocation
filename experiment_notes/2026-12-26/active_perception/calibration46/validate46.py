"""Fixed protocol: separate seeds for replication, matched N/V budgets, paired photographs."""
from outcome46 import *
from check import PRICES
from v37_data import take
from candidate_stop37 import cost
from functools import lru_cache

def static(ds,w):
    b=source(ds)[0];n,v=CAP[ds]
    # Follow the same pilot, commit all subsequent purchases in one batch.
    nmask=take(w.tables.one[:,0],b.i>=0,b.tie,n)
    vmask=w.pilot|take(w.tables.one[:,1],~w.pilot,b.tie,v-int(w.pilot.sum()))
    return nmask.astype(int)+2*vmask

def paths(ds,seed,method=None):
    if method is None:
        w=planner(ds,seed,mode='all',kind='lower')
    else:w=method(ds,seed)
    masks,order=controls42(ds,w)
    b=source(ds)[0]
    masks['static']=static(ds,w)
    masks['random']=np.random.default_rng(seed if seed is not None else 44).permutation(masks['plan'])
    prev=components(ds,seed)
    masks['uniform']=solve(ds,reprice(prev,np.zeros(2)))
    masks['v45']=solve(ds,policy(ds,prev,direction=1,center=True))
    for k,m in masks.items():
        assert budget(m)==CAP[ds]
        if k in ('plan','static','myopic'):assert np.all(m[w.pilot]>=2)
    return masks

def paired_rates(ds,h,reps=4000):
    # Reuse the same resampled groups for every external baseline comparison.
    b=source(ds)[0];refs=load(ds)[3]
    keys=list(h)
    y=dict(h,plan=h[keys[0]],five=refs['five'],eight=refs['eight'])
    assert keys[0]=='plan'
    draws=bootstrap(y,b.group,['five','eight',*keys],reps=reps)
    return {k:float((draws[:,:2]>draws[:,j+2:j+3]).all((1,2)).mean()) for j,k in enumerate(keys)}

def outcomes(ds,masks,tab):
    b=source(ds)[0]
    h={k:tab['11'][m,b.i] for k,m in masks.items()}
    for key in ('v43','v44'):h[key]=tab[key][masks['uniform'],b.i]
    h['C11matched']=tab['C11'][masks['plan'],b.i]
    for key in ('00','01','10'):
        for method in ('plan','myopic'):h[key+method]=tab[key][masks[method],b.i]
    return h

def test(ds,method=None,seeds=range(500,548),section='base'):
    print(ds,section,flush=True)
    tab=outcome(ds);b=source(ds)[0];refs=load(ds)[3]
    results=[]
    for seed in seeds:
        paths0=paths(ds,seed,method)
        h=outcomes(ds,paths0,tab)
        results.append(h)
    # Bootstrap all seeds with the same group weights, in blocks to bound memory.
    g=np.unique(b.group,return_inverse=True)[1].ravel()
    total=g.max()+1
    keys=['plan','v43','v44','v45','uniform','myopic','one_adv','static','simple','C11matched']
    rates={k:[] for k in keys}
    for l in range(0,len(results),12):
        batch=results[l:l+12]
        ref=batch[0]['plan']
        columns=[refs['five'],refs['eight']]+[h[k] for h in batch for k in keys]
        dif=np.stack([ref-x for x in columns],axis=1)
        per=np.zeros((total,*dif.shape[1:]))
        np.add.at(per,g,dif)
        rng=np.random.default_rng(30001228)
        a=np.zeros(len(columns)-2)
        for i in range(40):
            ix=rng.integers(total,size=(100,total))
            counts=np.bincount((ix+total*np.arange(100)[:,None]).ravel(),minlength=100*total).reshape(100,total)
            z=(counts@per.reshape(total,-1)).reshape(100,-1,5)
            a+=(z[:,:2].min(1)[:,None]>z[:,2:]).all(2).sum(0)
        for j,k in enumerate(keys):rates[k].extend(a[j::len(keys)]/4000)
    for k in keys:
        d=np.stack([(h['plan']-h[k]).sum(0) for h in results])
        r=np.array(rates[k])
        print(k,'over80',sum(r>.8),'min med max',np.percentile(r,[0,50,100]).round(4),'avg gain',d.mean(0).round(2),
              'total W/T/L',[int((np.sign(d.sum(1))==i).sum()) for i in (1,0,-1)],flush=True)
    print('factor avg net vs minus SL, DST, both',[(hname,np.mean([(h['plan']-h[hname]).sum() for h in results])) for hname in ('01plan','10plan','00plan')],flush=True)

if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):test(ds)
