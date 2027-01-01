"""Resample only the V pilot. Compare the same two query counts in every arm."""
from contrast42 import *

def primary(ds,seed=None,**kwargs):
    return robust_c(ds,seed=seed,name=.5,revisit=.5,**kwargs)

def controls42(ds,c):
    b,pos=source(ds)
    a,o=allocate(ds,c)
    swapped=np.maximum(c.tables.one[:,::-1],0.)
    for key,rank in [('one_adv',c.tables.one-swapped),('two_raw',c.tables.two+swapped)]:
        other=NS(**(vars(c)|dict(tables=NS(**(vars(c.tables)|dict(two=rank))))))
        a[key]=replay(b,pos,other,PRICES,CAP[ds],chunk=256)[0]
        assert budget(a[key])==CAP[ds]
    return a,o

def stress(ds,runs=12):
    result=[]
    keys=['myopic','simple','tight','one_adv','two_raw','eight','five']
    for seed in range(runs):
        a,_=controls42(ds,primary(ds,seed))
        y=score(ds,a)
        result.append([(y['plan']-y[k]).sum(0) for k in keys])
    z=np.array(result)
    print(ds,keys,'mean',z.sum(2).mean(0).round(2),'wins',(z.sum(2)>0).sum(0),
          'strict',(z>0).all(2).sum(0),'vs8',z[:,-2].mean(0).round(1),
          'raw planner vs myopic',(z[:,0]-z[:,4]).sum(1),flush=True)

if __name__=='__main__':
    for ds in sets:stress(ds)
