"""No labels: empirical observation model and two-step plan -> read/stop.
Use an already purchased V43 prefix. Only replace terminal second actions.
"""
import numpy as np
from types import SimpleNamespace as NS
from cache43 import geo,RADII,ARMS
# Wall-seconds per image, from previous 4x2080 Ti BCG / N / V measurements.
BASE=4.79173
COST=np.array([0.,4.412,14.1054,18.5174])

def initial(v,p):
    x=v.initial
    first=v.first
    assert np.all(((v.mask&first)==first)&((v.mask==3)|(v.mask==first)))
    y=p.branches[v.i,first]
    d=geo(x,y[:,None])
    close=(d[:,:6]<=200).sum(1)
    name=(d[:,6]<=200)
    common=3*name+np.searchsorted([1,4],close)
    tight=(d[:,:6]<=25).sum(1)>=3
    ctx=2*common+tight
    feature=np.column_stack([common,ctx,4*ctx+first])
    return NS(x=x,y=y,feature=feature,conflict=1-(close/6+name.astype(float))/2)

def redeem(x,y,q):
    # Terminal posterior support evaluated on one actual paid observation.
    # Limit support from repeated coordinates, do not accept an isolated new guess.
    if not len(x):return np.empty(0,bool),np.empty(0)
    d=geo(q,y)
    old=geo(x,y[:,None]);new=geo(x,q[:,None])
    def smooth(a):return np.nan_to_num(1/(1+(a[...,None]/RADII)**2)).mean(-1)
    repeats=(geo(x[:,:,None],x[:,None])<=25).sum(2).clip(1)
    w=np.isfinite(x[:,:,0])/np.sqrt(repeats)
    w[:,6]*=1.5
    w=w/w.sum(1,keepdims=True).clip(1)
    supported=(new<=200).any(1)
    # Discount the new observation when likely to be the same hallucination.
    admix=.20*np.where((new<25).sum(1)>=3,.5,1.)
    delta=(w*(smooth(new)-smooth(old))).sum(1)
    value=delta+admix*(1-smooth(d))-.16
    ok=(d>25)&np.isfinite(d)&supported&(value>0)
    return ok,np.where(ok,value,0.)

def learn(v,p,held):
    # Cross-dataset and photographer-disjoint. Target answers are never used.
    s=initial(v,p)
    keep=~(np.isin(v.group,held.group)|np.isin(v.ids,held.ids))
    assert keep.any() and not np.intersect1d(v.group[keep],held.group).size
    gains=np.column_stack([redeem(s.x,s.y,getattr(p,a))[1] for a in ARMS])
    return NS(f=s.feature[keep],cue=p.cue[keep],g=gains[keep],n=int(keep.sum()))

def law(memory,s):
    # Joint P(cue), P(cue)*E[posterior gain | cue, action], back off sparse cells.
    x=memory.f; z=memory.cue
    data=np.column_stack([np.ones(len(z)),memory.g])
    def counts(a,n):
        c=np.zeros((n,5,4));np.add.at(c,(a,z),data)
        return c
    h=counts(np.zeros(len(z),int),1)/len(z)
    for col,test in zip(x.T,s.feature.T):
        c=counts(col,max(col.max(),test.max())+1)[test]
        h=(c+32*h)/(c[:,:,0].sum(1)[:,None,None]+32)
    assert np.allclose(h[:,:,0].sum(1),1)
    return h

def backup(h,price,plan_cost,read_cost):
    mass=h[:,:,0]
    # The random crop is a control only. Available read actions: guided and whole.
    joint=h[:,:,[1,3]]
    conditional=joint/mass[:,:,None].clip(1.e-12)
    future=np.maximum(0,(conditional-price*read_cost).max(2))
    two=(future*mass).sum(1)-price*plan_cost
    one=np.maximum(0,joint.sum(1).max(1)-price*read_cost)-price*plan_cost
    assert (two>=one-1.e-10).all()
    return NS(conditional=conditional,mean=joint.sum(1),one=one,two=two)

def top(scores,active,count):
    pool=np.flatnonzero(active)
    ids=pool[np.argsort(-scores[pool],kind='stable')[:count]]
    mask=np.zeros(len(active),bool);mask[ids]=True
    return mask

def schedule(v,p,cost,mem,share=.25):
    s=initial(v,p)
    h=law(mem,s)
    # Sacrifice only final second queries. The stored first-action path is
    # reproducible because V43 never observes the answer to a second query for routing.
    paired=v.mask==3
    release=top(s.conflict,paired,round(share*paired.sum()))
    start=np.where(release,v.first,v.mask)
    assert ((start&v.first)==v.first).all()
    pos=p.branches[v.i,start]
    s.y=pos
    # For unreleased second queries keep V43. New actions only on prefixes.
    eligible=start==v.first
    freed=(COST[v.mask]-COST[start]).sum()
    c0=cost['plan'];c1=max(cost[a] for a in ARMS)
    # Same number of screens and reads for each main comparator. Reserve
    # two screens per read for the contingent stopping decision.
    k=min(int(freed/(2*c0+c1)),eligible.sum()//2)
    if k==0:raise ValueError('Insufficient budget for paired evaluation')
    price=np.sort(h[eligible,:,1].sum(1))[-k]/c1
    val=backup(h,price,c0,c1)
    # Terminal posterior value after a whole read needs no screen.
    def execute(a,b):
        q=pos.copy()
        for arm,mask in zip(('guided','full'),(a,b)):
            paid=getattr(p,arm)[mask]
            ok,_=redeem(s.x[mask],pos[mask],paid)
            q[np.flatnonzero(mask)[ok]]=paid[ok]
        return q
    def choose(kind):
        if kind=='bellman':order=val.two
        elif kind=='myopic':order=val.mean.max(1)
        elif kind=='simple':order=s.conflict
        elif kind=='random':order=np.random.default_rng(4307).random(len(v.i))
        else:raise KeyError(kind)
        screen=top(order,eligible,2*k)
        if kind=='bellman':
            # Only paid screen results are observed. Read quota uses the top k
            # conditional values, i.e. rank under the common hard budget.
            rank=np.zeros_like(val.mean)
            rank[screen]=val.conditional[screen,p.cue[screen]]
        elif kind=='myopic':rank=val.mean
        elif kind=='simple':
            rank=np.zeros_like(val.mean)
            rank[screen,0]=s.conflict[screen]+np.choose(p.cue[screen],[0,2,1,1,0])
        else:rank=np.column_stack([order,order*0])
        read=top(rank.max(1),screen,k)
        full=read&(rank[:,1]>rank[:,0])
        guided=read&~full
        estimate=BASE*len(v.i)+COST[start].sum()+screen.sum()*c0+read.sum()*c1
        assert estimate<=BASE*len(v.i)+COST[v.mask].sum()+1.e-6
        return NS(pos=execute(guided,full),m=start,screen=screen,read=read,full=full,
                  cost=estimate/len(v.i))
    arms={key:choose(key) for key in ['bellman','myopic','simple','random']}
    # A stronger control spends the saved screens on more reads. Every
    # guided crop still pays its own planner. Full-frame needs no proposal.
    for arm,idx in [('direct_full',1),('direct_guided',0)]:
        price_each=c1+(c0 if not idx else 0)
        read=top(val.mean[:,idx],eligible,int(freed/price_each))
        full=read&bool(idx)
        estimate=BASE+(COST[start].sum()+read.sum()*price_each)/len(v.i)
        arms[arm]=NS(pos=execute(read&~full,full),m=start,read=read,full=full,
                     screen=read&~full,cost=estimate)
    return arms
