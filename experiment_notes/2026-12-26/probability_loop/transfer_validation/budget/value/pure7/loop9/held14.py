"""Estimate response value against a held-out stochastic proposal on reference images."""
from scenarios14 import *
from copy import copy
from functools import lru_cache

def reserve(b,col):
    # Duplicate the greedy response in the vacant slot. Do not retain any
    # state (including the seed action) computed using the reserved proposal.
    x=copy(b)
    ix=np.arange(14)
    ix[col]=0
    for attr in ['P','spec','text','H','co']:
        setattr(x,attr,getattr(b,attr)[:,ix])
    x.D=b.D[:,ix][:,:,ix]
    x.hit=x.med=x.ref=x.gt=x.q=x.old=x.f=x.z=None
    valid=x.D[:,:6,:6].diagonal(axis1=1,axis2=2)<1e5
    x.a=np.where(valid,x.D[:,:6,:6].sum(2),np.inf).argmin(1)
    i=x.i;gap=x.D[i,x.a]
    weak=np.where((gap[:,6]<500)&x.spec[:,6],6,x.a)
    precise=np.where((gap[:,7]<200)&x.spec[:,7],7,weak)
    x.init=np.stack([weak,weak,precise,precise])
    return x

def labels14(b,col):
    x=reserve(b,col)
    t=np.stack([final(x,visible(x,np.full(len(x.i),v,bool),np.full(len(x.i),n,bool)),0,0) for v,n in product([False,True],repeat=2)])
    t=revise_table(x,restore(x,t,0,0),0,0)
    # This is the only use of the held-out draw in estimating utility.
    gap=b.D[b.i[:,None],t.T,col]
    gain=[]
    for rr in (RADII,[200,750,2500]):
        value=sum(1/(1+(gap/r)**2) for r in rr)
        change=np.column_stack([value[:,2]-value[:,0],value[:,1]-value[:,0],value[:,3]-value[:,2]])
        gain.extend([change,np.maximum(change,0),np.abs(change)])
    return pre(x),obs(x),np.column_stack(gain),x.group

@lru_cache(maxsize=3)
def history14(name):
    with np.load(DATA/(name+'_held.npz')) as z:
        assert str(z['model'])==ver13()
        return [z[k] for k in ['context','symbol','payoff','group']]

def predictive(b,ds):
    src=[s for s in DEV if s!=(ds if ds in DEV[:2] else 'original')]
    h,z,r,g=map(np.concatenate,zip(*(history14(s) for s in src)))
    exc=b.group if ds in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(g,exc)
    assert not np.intersect1d(g[keep],exc).size
    return freqbank(h[keep],z[keep],r[keep],pre(b),strength=120)

if __name__=='__main__':
    for name in sys.argv[1:] or DEV:
        b=cohort7(name)
        h,z,r,g=map(np.concatenate,zip(*(labels14(b,col) for col in range(1,6))))
        np.savez_compressed(DATA/(name+'_held.npz'),context=h,symbol=z,payoff=r,group=g,model=ver13())
        print(name,len(h),flush=True)
