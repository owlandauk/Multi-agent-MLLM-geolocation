"""Partial observation tree. No labels or archive access in this module."""
import numpy as np

R=(1,25,200,750,2500)
NV=6


def context(D,a,city):
    """Only direct coordinates and G have been acquired."""
    i=np.arange(len(a))
    assert D.shape==(len(i),7,7)
    da=D[i,a]
    local=da[:,:6]<=200
    both=local[:,:3].any(1)&local[:,3:].any(1)
    g=da[:,6]
    band=np.searchsorted([25,200,500,750,1500,2500],g)
    tight=(da[:,:6].max(1)<=25)&(g<=25)
    spread=np.searchsorted([1,3,5],local.sum(1))
    rival=((D[:,6,3:6]<=750).any(1)).astype(int)
    coarse=np.searchsorted([2,4],(da[:,:6]<=2500).sum(1))
    primary=band*2+city
    detail=(primary*2+tight)*4+spread
    fine=((detail*2+both)*2+rival)*3+coarse
    return np.column_stack([primary,detail,fine])


def symbol(eligible,specific,dv,vg):
    # 0..2 closed, 3..5 eligible. Visible only if V was paid.
    return (3*eligible+np.where(~specific,0,np.where((dv<=200)|(vg<=25),1,2))).astype(int)


def archive_events(D,sites,specific,city):
    """Observable signals of past probes. The four locations come from the same
    fixed aggregation rule with none, X, V or both actions. A distribution on
    their union gives a label-free proxy for expected threshold changes."""
    i=np.arange(len(D))
    ok=np.diagonal(D,axis1=1,axis2=2)<1e5
    ok[:,6]&=city
    ok[:,7]&=specific
    D0=D[:,:,[0,1,2,3,4,5,6,9,10,11,12,13]]
    near_v=D0[:,7].min(1)
    near_x=D0[:,8].min(1)
    # Discount repeated support within a model family.
    weights=ok*np.array([1.,.5,.5,1.,1.,1.,1.,1.,1.,.1,.1,.1,.1,.1])
    weights/=np.maximum(1,weights.sum(1,keepdims=True))
    observed=D[i[:,None],sites.T]
    same=np.minimum(near_x,D[:,8,7])
    changes=[]
    for j in (0,2):
        shift=D[i,sites[j],sites[j+1]]
        novelty=near_x if j==0 else same
        changes.extend([(shift>0.01),(shift>25),(novelty>25)&ok[:,8],(shift>2500),
                        ((shift>25)&(sites[j+1]==8)),((shift>0.01)&(sites[j+1]==8)&(novelty>25))])
    events=np.stack([*changes,(near_v>25)&ok[:,7],(D[i,sites[0],sites[2]]>.01)],axis=1)
    # Soft hit utility over a common, expanded candidate set. Shared radial
    # slack gives coherent paired correction/damage proxies.
    U=sum(1/(1+(observed/r)**2+(25/r)**2) for r in R)
    plus=[];minus=[]
    for old,new in ((0,1),(2,3),(0,2)):
        gap=U[:,new]-U[:,old]
        plus.append((weights*gap.clip(0)).sum(1))
        minus.append((weights*(-gap).clip(0)).sum(1))
    diff=np.stack(plus,1)-np.stack(minus,1)
    # Split the conditional measure for X by what can be observed AFTER buying it.
    # Branch 0 covers an existing site or an unchanged decision. Branches 1..3
    # cover a new X selected within the region or beyond both regional thresholds.
    symbols=[];joint=[]
    for j in (0,1):
        is_new=events[:,j*6+5]
        shift=D[i,sites[2*j],8]
        symbol=is_new*(1+np.searchsorted([200,2500],shift))
        symbols.append(symbol)
        indicator=(symbol[:,None]==np.arange(4))
        joint.extend([indicator,indicator*diff[:,j,None]])
    return np.column_stack([events,diff,np.stack(plus,1),np.stack(minus,1),*joint,*symbols])


def calibrate(ref,code,features,target,smooth=24):
    """Dirichlet posterior predictive over observed trajectory atoms. Back off
    to coarser bins; returns P(V) and conditional first moments of each outcome."""
    assert ref.shape[1]==target.shape[1] and np.max(code)<NV
    width=features.shape[1]+1
    Y=np.zeros((len(ref),NV,width))
    ii=np.arange(len(ref))
    Y[ii,code,0]=1.
    Y[ii,code,1:]=features
    mass=np.broadcast_to(Y.mean(0),(len(target),NV,width))
    for j in range(target.shape[1]):
        total=np.zeros((max(ref[:,j].max(),target[:,j].max())+1,NV,width))
        np.add.at(total,ref[:,j],Y)
        exact=total[target[:,j]]
        mass=(exact+smooth*mass)/(exact[:,:,0].sum(1)[:,None,None]+smooth)
    p=mass[:,:,0]
    assert np.allclose(p.sum(1),1)
    return p,mass[:,:,1:]/np.maximum(p[:,:,None],1e-20)


def bellman(p,skip,v_reward,x_reward,price):
    """V or skip it, followed by stop or X. Static hidden atom is the full
    potential response trajectory. Only its V partition is revealed at stage 1.
    The terminal action resolves acquired sites, including the new V and X."""
    assert p.shape==x_reward.shape
    future=np.maximum(0,x_reward-price)
    future[:,:3]=0.
    immediate=(p*v_reward).sum(1)
    return immediate+(p*future).sum(1)-np.maximum(0,skip-price),immediate
