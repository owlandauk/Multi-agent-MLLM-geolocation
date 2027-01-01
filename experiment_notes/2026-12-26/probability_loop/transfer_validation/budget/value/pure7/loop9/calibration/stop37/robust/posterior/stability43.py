"""Reproducible pilot sensitivity, independent from photographer bootstrap seeds."""
from final43 import *

@lru_cache(maxsize=1)
def scoring_table(ds):
    b=source(ds)[0]
    masks=[np.full(len(b.i),j) for j in range(4)]
    pts=np.stack([coordinates(ds,m) for m in masks])
    return np.stack([hits(ds,p) for p in pts])

def repeat(ds,policy,seeds):
    b=source(ds)[0]
    delta=[];rates=[]
    for seed in seeds:
        c=policy(ds,seed)
        a,o=controls42(ds,c)
        table=scoring_table(ds)
        y={k:table[m,b.i] for k,m in a.items()}
        y.update(five=load(ds)[3]['five'],eight=load(ds)[3]['eight'])
        keys=['myopic','one_adv','simple','tight']
        delta.append([(y['plan']-y[k]).sum(0) for k in keys])
        if ds=='disjoint':
            z=bootstrap(y,b.group,['five','eight'])
            rates.append((z>0).all((1,2)).mean())
    d=np.stack(delta)
    print(ds,policy.__name__,len(seeds),'net',d.sum(2).mean(0).round(2),'wins',(d.sum(2)>0).sum(0),
          'strict',(d>0).all(2).sum(0),'joint',np.percentile(rates,[0,50,100]) if rates else '',
          'over80',sum(v>.8 for v in rates),flush=True)

if __name__=='__main__':
    for ds in sets[::-1]:
        for plan in [candidate,pilot43]:
            repeat(ds,plan,range(12))
            if ds=='disjoint':repeat(ds,plan,range(12,44))
