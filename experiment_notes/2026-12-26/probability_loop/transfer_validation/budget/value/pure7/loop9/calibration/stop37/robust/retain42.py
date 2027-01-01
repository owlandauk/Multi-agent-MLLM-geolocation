"""Conservative stopping after purchase: roll back moves that lose independent support."""
from stress42 import *
from v37_data import visible

def evidence(b,m,base,proposal):
    s=visible(b,m>=2,m%2==1)
    pts=np.where(s.ok[:,:,None],b.P,np.nan)
    valid=s.ok & (s.spec | (np.arange(14)<6))
    # One unit per prompt family. Names, including G, share their unit.
    family=np.array([0]*6+[1,2,-1]+[1]*5)
    w=np.zeros_like(valid,float)
    for k in (0,1,2):
        take=valid & (family==k)
        w+=take/take.sum(1,keepdims=True).clip(1)
    def mass(x):
        d=geo(x[:,None],pts)
        return np.stack([(w*np.nan_to_num(1/(1+(d/r)**2))).sum(1) for r in [1,25,200,750,2500]],1)
    return mass(proposal)-mass(base)

def veto(ds,m,o):
    b,pos=source(ds)
    new=pos[b.i,m]
    for mode,old in [('first',np.where(m==3,o,0)),('initial',np.zeros_like(o))]:
        prior=pos[b.i,old]
        d=evidence(b,m,prior,new)
        shift=geo(prior,new)
        # Compare with already paid decisions only, keep local refinements unchanged.
        for rule,loss in [('mean',d.mean(1)),('region',d[:,2:].mean(1)),('pareto',d.max(1))]:
            for margin in (0.,.1,.25):
                skip=(loss < -margin)&(shift>25)
                for limit in [750,2500,np.inf]:
                    yield (mode,rule,margin,limit),np.where(skip&(shift<=limit),old,m)

def trial(ds):
    c=primary(ds)
    a,o=allocate(ds,c)
    m=a['plan']
    masks=dict(veto(ds,m,o))
    assert all(((k&m)==k).all() for k in masks.values())
    b,t,h,ref=load(ds)
    return {k:(h[v,b.i]-h[m,b.i]).sum(0) for k,v in masks.items()}
if __name__=='__main__':
    data=[trial(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        if z.sum(1).min()>=0 or z[3].sum()>=5:print(k,z.sum(1),z[3],flush=True)
