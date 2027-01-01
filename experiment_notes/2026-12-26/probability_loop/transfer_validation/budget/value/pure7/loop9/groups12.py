"""Non-overlapping photographer stress tests, on the development cohort only."""
from locked12 import *
from types import SimpleNamespace
def slice12(b,idx):
    x=SimpleNamespace()
    for key,v in vars(b).items():
        if isinstance(v,np.ndarray):
            if key in ['q','init']:setattr(x,key,v[:,idx])
            elif v.shape and len(v)==len(b.i):setattr(x,key,v[idx])
    x.i=np.arange(len(idx))
    x.nlim=x.paid.sum()
    x.vlim=round(len(idx)*19281/21423)
    x.v=take(x.q[3],x.i>=0,x.tie,x.vlim)
    return x
def independent(b,idx,p,u):
    x=slice12(b,idx)
    # Recalculate context statistics after forming the batch.
    pp=updated(x,p[idx])
    q,now,n=route12(x,pp,u[idx])
    t=np.stack([final(x,visible(x,np.full(len(idx),v,bool),np.full(len(idx),f,bool))) for v,f in product([0,1],repeat=2)])
    t=restore(x,t)
    k=simulate(x,t,q,n)
    c=decide(visible(x))
    return x.hit[x.i,k],x.hit[x.i,c]
def bootstrap(y,g,reps=4000):
    _,inv=np.unique(g,return_inverse=True)
    agg=np.zeros((inv.max()+1,y.shape[1]),int)
    np.add.at(agg,inv,y)
    rng=np.random.default_rng(30001228);ng=len(agg)
    return np.stack([np.bincount(rng.integers(ng,size=ng),minlength=ng)@agg for _ in range(reps)])
def grouped():
    ds='original'
    b=cohort7(ds)
    rng=np.random.default_rng(20261230)
    a,inv=np.unique(b.group,return_inverse=True)
    groups=np.array_split(rng.permutation(len(a)),10)
    p,u,_=forecast(ds)
    hits=[];ref=[];idxs=[]
    base=b.hit[b.i,five_medoid(b)]
    for ids in groups:
        j=np.flatnonzero(np.isin(inv,ids))
        full,c=independent(b,j,p,u)
        delta=np.column_stack([full-b.med[j],full-base[j]])
        boot=bootstrap(delta,b.group[j])
        print(len(j),round((boot.min(1)>0).mean(),3),delta.sum(0)[2:5],(full-c).sum(),flush=True)
        hits.append(full);ref.append(c);idxs.append(j)
    j=np.concatenate(idxs)
    assert np.array_equal(np.sort(j),b.i)
    full=np.concatenate(hits)
    print('pooled', (full-b.med[j]).sum(0),(full-np.concatenate(ref)).sum(0))
if __name__=='__main__':grouped()
