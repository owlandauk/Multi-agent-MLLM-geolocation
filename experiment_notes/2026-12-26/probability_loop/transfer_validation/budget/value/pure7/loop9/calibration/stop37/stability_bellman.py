"""Fixed masks per run; bootstrap photographers jointly across all arms."""
import numpy as np
from allocations import schedule,hybrid_world,sets,source,score,budget,cost,run,combined
from candidate_stop37 import evaluation2

def bootstrap(y,group,keys,seed=30001228,reps=4000):
    _,g=np.unique(group,return_inverse=True)
    total=g.max()+1
    diff=np.stack([y['plan']-y[k] for k in keys],1)
    per=np.zeros((total,len(keys),5))
    np.add.at(per,g,diff)
    active=per.any((1,2))
    rng=np.random.default_rng(seed)
    draws=[]
    for j in range(0,reps,100):
        sample=rng.integers(total,size=(min(reps-j,100),total))
        mass=np.bincount((sample+total*np.arange(len(sample))[:,None]).ravel(),
                         minlength=total*len(sample)).reshape(-1,total)
        draws.append((mass[:,active]@per[active].reshape(active.sum(),-1)).reshape(-1,len(keys),5))
    return np.concatenate(draws)

def evaluate(ds,seeds=12):
    b=source(ds)[0]
    w=hybrid_world(ds)
    a,o=schedule(ds,w)
    y=score(ds,a)
    frozen=evaluation2(ds)[3]['full']
    print(ds,'V,N',budget(a['plan'])[::-1], 'both first N/V', np.bincount(o[a['plan']==3],minlength=3)[1:],
        'est cost',round(cost(a['plan']),3),'saving',round(100*(1-cost(a['plan'])/cost(frozen)),2))
    for k in ['plan','simple','myopic','tight','full']:
        d=y[k]-y['stop']
        print(k,'fix/break',(d>0).sum(),(d<0).sum(),'imgs',(d>0).any(1).sum(),(d<0).any(1).sum())
    keys=['five','eight','myopic','simple','tight','full','c11']
    out=bootstrap(y,b.group,keys)
    print('joint vs 7+8',np.mean((out[:,:2]>0).all((1,2))))
    for j,k in enumerate(keys):
        d=out[:,j].sum(1)
        print(k,(y['plan']-y[k]).sum(0),'win',np.mean((out[:,j]>0).all(1)),
             'net',np.mean(d>0),'CI',np.percentile(d,[2.5,97.5]))
    for tag,settings in [('pilot',[dict(seed=i) for i in range(seeds)]),
                         ('batch',[dict(chunk=i) for i in (32,64,128,512)])]:
        delta=[]
        for arg in settings:
            arms,_=schedule(ds,w,**arg)
            z=score(ds,arms)
            delta.append([(z['plan']-z[k]).sum(0) for k in keys])
        d=np.array(delta)
        print(tag,'wins',np.sum((d>0).all(2),0),'net wins',np.sum(d.sum(2)>0,0),'net means',d.sum(2).mean(0).round(1),flush=True)
if __name__=='__main__':
    for ds in sets:evaluate(ds)
