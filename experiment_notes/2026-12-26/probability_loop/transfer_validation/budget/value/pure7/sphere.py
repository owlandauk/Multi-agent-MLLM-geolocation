"""Exploratory spherical actions for high uncertainty regions."""
from experiment import *
from evidence7 import popularity

def embed(coords):
    lat,lon=np.moveaxis(np.radians(coords),-1,0)
    return np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],-1)

def distance3(x,y):
    angle=np.arccos(np.clip((x*y).sum(-1),-1.,1.))
    return np.nan_to_num(angle*6371,nan=1e6)

def project(b,s,k):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy()
    ok[:,7]&=s.spec[:,7]
    P=np.where(ok[:,:,None],b.P,np.nan)
    base=embed(P)
    old=base[i,k]
    freq=popularity(s.cc)
    da=D[i,a]
    eligible=((da[:,:6]<=750).sum(1)<=4)|(D[i,a,k]>750)
    W=ok*(1-freq)
    # Choose the closest point on an arc that can cover a new hypothesis.
    # No GPS labels enter the construction or scoring of the points.
    mask=eligible&ok[i,k]
    j=np.flatnonzero(mask)
    st=old[j,None];targets=base[j]
    theta=D[j,k[j]]
    axis=targets-(targets*st).sum(2,keepdims=True)*st
    axis/=np.maximum(1e-10,np.linalg.norm(axis,axis=2,keepdims=True))
    cand=[st]
    for r in [200,750,2500]:
        dist=np.maximum(0,theta-.84*r)
        step=np.where((dist<=.85*r)&(theta<1e5),dist,0)
        phi=step[:,:,None]/6371
        cand.append(st*np.cos(phi)+np.nan_to_num(axis)*np.sin(phi))
    new=np.concatenate(cand,axis=1)
    g=6371*np.arccos(np.clip(new@targets.swapaxes(1,2),-1.,1.))
    g=np.nan_to_num(g,nan=1.e6)
    return j,new,g,W[j]

def trial(b):
    s=view(b); k=terminal(s,'oploc')
    j,new,g,W=project(b,s,k)
    i=s.i
    old=s.D[i,k]
    gt=embed(b.gt)
    gtnew=distance3(new,gt[j,None])
    o=b.hit[i,k]
    assert np.array_equal(o[j],(gtnew[:,0,None]<=RADII))
    y={'base':(o-b.ref).sum(0)}
    local=s.spec[j,k[j]]
    for scale in [200,750,2500]:
        weight=W[:,None,:]
        def F(r,noise):
            return (weight*.5*(1+np.tanh((r-g)/noise))).sum(2)
        value=F(200,150)+F(750,300)+F(2500,500)
        val={200:value,750:F(750,300)+F(2500,500),2500:F(2500,500)}[scale]
        # Penalize displacing an observed point. Cost increases with local support.
        far=g[np.arange(len(j))[:,None],np.arange(new.shape[1]),k[j,None]]
        quality=(old[j,:6]<=200).sum(1)*.25+local+.25
        for harm in [.5,1.,2.]:
            score=val-harm*quality[:,None]*((far>1)+(far>25)*.5)
            idx=score.argmax(1)
            for tag,m in [('all',i[j]>=0),('low',~local),('weak',(old[j,:6]<=200).sum(1)<=1)]:
                q=np.where(m,idx,0)
                hit=gtnew[np.arange(len(j)),q,None]<=RADII
                y[str(scale)+'/'+str(harm)+tag]=np.r_[(hit-o[j]).sum(0)]
    return y
if __name__=='__main__':
    d=[trial(load7(ds)) for ds in DEV]
    disp({k:np.stack([r[k] for r in d]) for k in d[0]})
