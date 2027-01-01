"""Experimental, training-free early stopping on frozen V37 terminals.

The two action types are V (hierarchical inference) and N (five name samples).
The gain is an unlabeled support proxy, not a calibrated probability of correctness.
Historical response priors exclude the target cohort and overlapping photographers.
"""
from functools import lru_cache
from types import SimpleNamespace as NS
from v37_data import (np, take, feature, obs, DEV, cohort7, ref, freqbank,
                      immediate, load, routes, F37, sets)

def initial(b):
    return NS(i=b.i, a=b.a, tie=b.tie, D=b.D[:,:7,:7], text=b.text[:,:7],
              co=b.co[:,:7], spec=b.spec[:,:7])

def event_n(b, n):
    """Classify a paid N response by its agreement with the two anchors."""
    i=b.i[n]
    g=(b.D[i,9:,6] <= 750).sum(1)
    direct=(b.D[i,9:,b.a[n]] <= 750).sum(1)
    cluster=(b.D[i,9:,9:] <= 750).sum(2).max(1)
    z=np.full(len(n),-1)
    z[n]=np.select([(g>=3)&(direct>=3), direct>=3, g>=3, cluster>=3,
                    g>direct, g<direct], [0,1,2,3,4,5], 6)
    return z

def context(x):
    d=x.D[x.i,x.a]
    a=2*np.searchsorted([1,25,200,750,2500],d[:,6])+(x.spec[:,6]&x.text[:,6])
    def band(radius):
        return np.searchsorted([1,3,5],(d[:,:6]<=radius).sum(1))
    b=4*a+band(750)
    c=4*b+band(25)
    return np.column_stack([a,b,c,2*c+(x.text[:,:6].sum(1)>3)])

@lru_cache(None)
def history(k):
    b=cohort7(k)
    return context(initial(b)),obs(b),event_n(b,b.i>=0),b.group

@lru_cache(None)
def priors(ds):
    src=[k for k in DEV if k!=(ds if ds in DEV[:2] else 'original')]
    features,v,n,group=map(np.concatenate,zip(*(history(k) for k in src)))
    target=cohort7(ds)
    excluded=target.group if ds in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(group,excluded)
    assert not np.intersect1d(group[keep],excluded).size
    def probs(z):
        return freqbank(features[keep],z[keep],np.ones((keep.sum(),1)),context(initial(target)))[0]
    return probs(v),probs(n)[:,:7]

def utility(x,p):
    d=x.D[x.i,x.a,:6]
    tight,city,region,near,wide=[(d<=r).mean(1) for r in (1,25,200,750,2500)]
    conf,conflict,g,specific=feature(x,True,True)
    local=(city+.5*region)/1.5
    repair=local*(.5+.5/(1+(g/200)**2))*(1-.5*tight)
    local_gain=repair[:,None]*np.array([0,0,1,1,.25,.25,0,0])
    regional=(conflict+1-wide)[:,None]*np.array([0,0,.1,.5,.5,.25,.1,0])
    risk=(conf*(1-.5*near))[:,None]*np.array([0,0,0,0,.5,.25,1,1])
    expected=(p*local_gain).sum(1)+.25*((p*regional).sum(1)-(p*risk).sum(1))
    names=1/(1+(2000/np.maximum(g,1))**2)+.25*(1-wide)*(~specific)
    return NS(n0=names,near=near,loc=local,tight=tight,local=expected,p=p,
              nn=names[:,None]*[1,1,.25,.5,.5,1,1,1],simple=immediate(x,True,True))

def buy(b,priority,count):
    return take(priority,b.i>=0,b.tie,int(count))

def values(b,f,p,pilot):
    # The pilot has already purchased V. Estimate specificity without labels.
    specificity=(b.spec[pilot,7].sum()+1)/(pilot.sum()+2)
    reliability=max(2*specificity-1,0)**2
    regional=reliability*(f.p[:,3:].sum(1)+.25)*f.n0.clip(0,1)
    before=f.local+.25*regional
    after=f.local[:,None]*[.25,.25,.5,.75,.75,.75,1]+regional[:,None]*[0,.25,.5,.5,.75,1,1.5]
    after=before[:,None]+(after-before[:,None])*(1-f.near+.1)[:,None]
    before=.5*(before+(p*after).sum(1))
    return before-.15*f.tight,after-.15*f.tight[:,None]

def option(p,after,price=.175):
    # Value of observing N before the final buy-V vs stop decision.
    return (p*np.maximum(after-price,0)).sum(1)-np.maximum((p*after).sum(1)-price,0)

def compute(b,f,p,pilot,weight=.25):
    assert np.allclose(p.sum(1),1)
    before,after=values(b,f,p,pilot)
    priority=f.n0+weight*np.where(pilot,0.,option(p,after))
    n=buy(b,priority,min(int((priority>.5).sum()),b.nlim))
    z=event_n(b,n)
    q=before.copy()
    q[n]=after[n,z[n]]
    budget=min(b.vlim-pilot.sum(),int(((q>.175)&~pilot).sum()))
    v=pilot|take(q,~pilot,b.tie,budget)
    return 2*v+n,before,after

def cost(m):
    # Transfer of measured stage averages on 44. Not actual timings on these images.
    return 4.79173+14.1054*(m>=2).mean()+4.412*(m%2).mean()

def program(ds,seed=None):
    b,t,h,ref=load(ds)
    pv,p=priors(ds)
    f=utility(initial(b),pv)
    order=np.zeros(len(b.i)) if seed is None else np.random.default_rng(seed).random(len(b.i))
    pilot=buy(b,order,round(.05*len(b.i)))
    return b,t,h,ref,f,pilot,p

def evaluation2(ds,seed=None):
    b,t,h,ref,f,pilot,p=program(ds,seed)
    m,before,after=compute(b,f,p,pilot)
    vc,nc=sum(m>=2),sum(m%2)
    def no_lookahead(static=False):
        n=buy(b,f.n0,nc)
        q=before.copy()
        if not static:
            q[n]=after[n,event_n(b,n)[n]]
        v=pilot|take(q,~pilot,b.tie,vc-pilot.sum())
        return 2*v+n
    def simple(priority):
        v=buy(b,priority,vc)
        q=f.n0.copy()
        q[v]=f.nn[b.i[v],after_v(b,v)[v]]
        return 2*v+buy(b,q,nc)
    masks={'stop':m,'myopic':no_lookahead(),'static':no_lookahead(True),
           'simple':simple(f.simple),'tight':simple(f.loc)}
    with np.load(F37/ds/'arms.npz') as z:
        masks['full']=routes(b,z['q111'],z['n111'])
    y={k:h[m,b.i] for k,m in masks.items()}
    y.update(five=ref['five'],eight=ref['eight'],previous=ref['simple'],base=h[0])
    return b,t,h,masks,y

def after_v(b,v):
    # Only index acquired images. Unpaid items retain a sentinel response.
    i=b.i[v]; a=b.a[v]; d=b.D[i,7,:7]
    z=np.full(len(v),-1)
    aa=d[np.arange(len(i)),a]<=750
    gg=d[:,6]<=750
    z[v]=np.select([~b.spec[v,7],~b.text[v,7],aa&gg,aa,gg,d[:,:6].min(1)<=750,b.conf[v,0]>=.7],[0,1,2,3,4,5,6],7)
    return z
