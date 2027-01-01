"""Location-specific spatial uncertainty. A source may be outside all known modes."""
import numpy as np
from scipy.special import chndtr
from candidate_stop37 import initial, feature

def integrate(dist,sd):
    # Tangent-plane isotropic Gaussian. Use the noncentral chi-square CDF near
    # a boundary, and the 8-sigma limit elsewhere to avoid numerical overflow.
    scale=sd[:,None,:]
    total=np.zeros_like(dist)
    for r in [1,25,200,750,2500]:
        z=(r-dist)/scale
        near=np.abs(z)<8
        side=np.broadcast_to(r/scale,dist.shape)[near]
        offset=side-z[near]
        small=offset<50
        part=z[near]
        from scipy.special import ndtr
        prob=ndtr(part-.5/np.maximum(offset,1))
        prob[small]=chndtr(side[small]**2,2.,offset[small]**2)
        total[near]+=prob
        total+=z>=8
    return total/5

def resolved(b,w,dist,mode):
    x=initial(b)
    conf,conflict,g,city=feature(x,True,True)
    tight=(x.D[x.i,x.a,:6]<=25).sum(1)/6
    consensus=(x.D[x.i,x.a,:6]<=750).sum(1)/6
    within=np.nan_to_num(1/(1+(b.D[:,7,:7]/200)**2))
    link=within[:,:6].mean(1)+within[:,6]
    link=np.minimum(1,link)
    valid=b.street & b.spec[:,7]
    sd=np.where(b.spec,10.,350.)
    sd[:,:6]=25.
    sd[:,7]=np.where(valid,.75,sd[:,7])
    if mode=='uncertain':
        sd[:,7]=np.where(valid,2.,sd[:,7])
    if mode!='blur':
        # Repeated evidence is useful for localization, but not independent confirmation.
        w[:,7]*=(.15+.85*link)
        if mode=='street':
            w[:,7]*=(1+valid*link)
        if mode=='consensus':
            w[:,7]*=.5+.5*consensus
        w/=w.sum(1,keepdims=True).clip(1.e-12)
        # Vacuous mass on an unseen location contributes no hit at any radius.
        strength=conf*(1-conflict)
        if mode=='strict':strength*=.15+.85*tight
        if mode=='uncertain':strength*=.25+.75*consensus
        w*=strength[:,None]
    return (integrate(dist,sd)*w[:,None]).sum(2)

def hybrid(b,w,dist):
    """Two regimes: local landmark identification and resolving a regional conflict."""
    x=initial(b)
    conf,conflict,g,city=feature(x,True,True)
    tight=(x.D[x.i,x.a,:6]<=25).sum(1)/6
    sd=np.where(b.spec,10.,350.)
    sd[:,:6]=25.
    sd[:,7]=np.where(b.street,.75,sd[:,7])
    kernels=integrate(dist,sd)
    cover=1/(1+(b.D[:,7,:7]/200)**2)
    link=np.minimum(1,cover[:,:6].mean(1)+cover[:,6])
    w[:,7]*=(.15+.85*link)
    w/=w.sum(1,keepdims=True).clip(1.e-12)
    strength=conf*(1-conflict)*(.15+.85*tight)
    local=(kernels*w[:,None]).sum(2)*strength[:,None]
    # At broad scales a coherent independent name cluster can resolve a
    # disagreement between a proposed coordinate and the geocoded place.
    corr=1/(1+(b.D[:,9:,9:]/750)**2)
    mass=w[:,9:]*(.5+corr.sum(2))
    names=mass/mass.sum(1,keepdims=True).clip(1.e-12)
    regional=(kernels[:,:,9:]*names[:,None]).sum(2)
    far=1/(1+(2000/np.maximum(g,1))**2)
    return local,regional,far
