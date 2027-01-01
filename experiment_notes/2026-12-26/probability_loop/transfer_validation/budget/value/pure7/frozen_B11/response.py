"""Empirical two-stage POMDP using archived responses from other cohorts.
First buy a hierarchical reading V or skip, then choose a batch of five names N.
No true coordinates or scores are inputs. Counts are over paid reference queries.
"""
import numpy as np

def context(d,a,city):
    i=np.arange(len(d))
    da=d[i,a]
    band=np.searchsorted([25,200,750,1250,2000,2500,5000],da[:,6])
    count=np.searchsorted([1,3,5],(da[:,:6]<=750).sum(1))
    large=np.searchsorted([2,4],(da[:,:6]<=2500).sum(1))
    primary=band*2+city
    detail=primary*4+count
    return np.column_stack([primary,detail,detail*3+large])

def symbol(d,a,specific):
    i=np.arange(len(d))
    return np.select([~specific,d[i,a,7]<=200,d[:,6,7]<=200,d[i,a,7]<=2500],[0,1,2,3],4)

def reward(d,points,spec):
    # Potential-response atom. A location mixture defined on the reference
    # responses is the hidden truth proxy, common to all four terminal actions.
    i=np.arange(len(d))
    valid=d.diagonal(axis1=1,axis2=2)<1e5
    valid[:,7]&=spec[:,7]
    w=valid*np.where(spec | (np.arange(14)<6),1.,.25)
    w/=np.maximum(1,w.sum(1,keepdims=True))
    gap=d[i[:,None],points.T]
    U=sum(1/(1+(gap/r)**2+(min(r,25)/r)**2) for r in (1,25,200,750,2500))
    u=(w[:,None]*U).sum(2)
    shift=np.column_stack([d[i,points[s],points[t]] for s,t in [(0,2),(0,1),(2,3)]])
    return np.column_stack([u[:,2]-u[:,0],u[:,1]-u[:,0],u[:,3]-u[:,2],shift>200,shift>2500])

def prior(f,z,r,target,strength=24):
    hist=np.zeros((len(f),5,r.shape[1]+1))
    hist[np.arange(len(f)),z,0]=1
    hist[np.arange(len(f)),z,1:]=r
    mass=hist.mean(0)
    for j in range(3):
        bank=np.zeros((1+max(f[:,j].max(),target[:,j].max()),5,r.shape[1]+1))
        np.add.at(bank,f[:,j],hist)
        exact=bank[target[:,j]]
        mass=(exact+strength*mass)/(exact[:,:,0].sum(1)[:,None,None]+strength)
    p=mass[:,:,0]
    assert np.allclose(p.sum(1),1)
    return p,mass[:,:,1:]/p.clip(1e-12)[:,:,None]

def bellman(p,u,price=.01):
    # The skip branch cannot see V. Integrate BEFORE taking that maximum.
    now=(p*u[:,:,0]).sum(1)
    skip=(p*u[:,:,1]).sum(1)
    later=u[:,:,2]
    q=now+(p*np.maximum(later-price,0)).sum(1)-np.maximum(skip-price,0)
    return q,now,skip,later
