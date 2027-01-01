"""Cluster-paired final replication. Each random seed uses identical bootstrap draws."""
from evaluate46 import *
from validate46 import paths,outcomes
from v37_data import take
import json

def shared_rates(ds,hh,names,reps=4000):
    b=source(ds)[0];g=np.unique(b.group,return_inverse=True)[1].ravel()
    total=g.max()+1
    ref=load(ds)[3];base=hh[0]['plan']
    # Aggregate seed-invariant control differences once, seed-dependent ones
    # only over photographers whose results change.
    r=np.zeros((total,10))
    np.add.at(r,g,np.concatenate([base-ref['five'],base-ref['eight']],axis=1))
    cols=[base-h[k] for h in hh for k in names]
    x=np.stack(cols,1)
    per=np.zeros((total,len(cols),5),dtype=np.int16)
    np.add.at(per,g,x)
    active=per.any((1,2))
    arr=per[active].reshape(active.sum(),-1).astype(float)
    rng=np.random.default_rng(30001228);rates=np.zeros(len(cols))
    for j in range(0,reps,100):
        size=min(100,reps-j)
        ix=rng.integers(total,size=(size,total))
        count=np.bincount((ix+total*np.arange(size)[:,None]).ravel(),minlength=size*total).reshape(size,total)
        threshold=(count@r).reshape(size,2,5).min(1)
        vals=(count[:,active]@arr).reshape(size,len(cols),5)
        rates+=(threshold[:,None]>vals).all(2).sum(0)
    return (rates/reps).reshape(len(hh),len(names))
def cohort(ds,method=plan,seeds=range(600,648)):
    b=source(ds)[0];tab=outcome(ds)
    names=['plan','v45','myopic','one_adv','static']
    h=[];savings=[];caps=CAP[ds]
    for seed in seeds:
        c=method(ds,seed)
        m1=solve(ds,c)
        masks={'plan':m1,'v45':solve(ds,policy(ds,components(ds,seed),direction=1,center=True)),
               'static':static(ds,c)}
        masks['myopic']=replay(b,source(ds)[1],c,PRICES,caps,depth=1,chunk=256)[0]
        swap=np.maximum(c.tables.one[:,::-1],0.)
        rank=c.tables.one-swap
        from types import SimpleNamespace as NS
        alt=NS(**(vars(c)|dict(tables=NS(**(vars(c.tables)|dict(two=rank))))))
        masks['one_adv']=solve(ds,alt)
        assert all(budget(t)==caps for t in masks.values())
        assert np.all(m1[c.pilot]>=2)
        h.append({k:tab['11'][v,b.i] for k,v in masks.items()})
    rates=shared_rates(ds,h,names)
    for j,k in enumerate(names):
        diff=np.array([(row['plan']-row[k]).sum(0) for row in h])
        print(ds,k,'over',int(sum(rates[:,j]>.8)),'range',np.percentile(rates[:,j],[0,50,100]).round(4),
              'gain',diff.mean(0).round(2),'W/T/L',[int((np.sign(diff.sum(1))==v).sum()) for v in (1,0,-1)],flush=True)
    return rates
if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):cohort(ds)
