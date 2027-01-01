"""Use nested geographic events and overlap to regularize hit differences."""
from check import *

def estimates(s,prob,rel):
    base=prob-prob[:,:1]
    # The closer two candidate disks are, the more evidence is shared.
    ratio=np.clip(np.nan_to_num(s.gap[:,:,None])/(2*RADII),0,1)
    distinct=(2/np.pi)*(np.arcsin(ratio)+ratio*np.sqrt(1-ratio**2))
    yield 'v44',base
    yield 'overlap',base*distinct
    # In disjoint disks both locations cannot be correct. Keep incumbent's
    # marginal support and discount the challenger when sources repeat it.
    excess=np.maximum(0,prob+prob[:,:1]-1)
    bound=base-excess*distinct
    yield 'exclusive',bound
    diag=rel.conflict
    # Discount only the probability that contradicts an existing belief.
    repair=prob*(1-prob[:,:1]);loss=prob[:,:1]*(1-prob)
    yield 'cautious',bound-repair*diag*distinct
    yield 'overlap_exclusive',bound*distinct

def explore(ds):
    m,p=freeze(ds);s=state(ds,m);x=context45(ds,s)
    rel=combine(relation(ds,s,x))
    pr=project(ds,fuse(opinions(s)))
    pos={};scores={}
    for name,q in estimates(s,pr,rel):
        scores[name]=q
        joint=NS(diff=q,conflict=rel.conflict)
        sig=signals(s,x,joint)
        far=selection(s,x,sig,'shared','far',1,.30)
        mid=selection(s,x,sig,'orphan','mid',5,.30)
        pos[name]=np.where(far>0,far,mid)
    # Diagnostic panel. Mask and reweight without using truth to propose.
    valid=s.valid&(s.gap>25)
    wt=np.zeros_like(valid,dtype=float)
    for start in range(0,len(b:=s.r.i),512):
        sl=slice(start,start+512)
        pairs=geo(s.q[sl,:,None],s.q[sl,None])
        wt[sl]=valid[sl]/((pairs<=25)&valid[sl,None]).sum(2).clip(1)
    wt/=wt.sum(1,keepdims=True).clip(1)
    gt=load(ds)[0].gt
    hit=(geo(s.q,gt[:,None])[:,:,None]<=RADII).astype(np.int8)
    target=hit-hit[:,:1]
    print(ds)
    for name,q in scores.items():
        err=(((target-q)**2)*wt[:,:,None]).sum((0,1))/wt.sum()
        print(name,err.mean().round(5),err[2].round(5),'net',target[b,pos[name]].sum(0),flush=True)

if __name__=='__main__':
    for ds in sets:explore(ds)
