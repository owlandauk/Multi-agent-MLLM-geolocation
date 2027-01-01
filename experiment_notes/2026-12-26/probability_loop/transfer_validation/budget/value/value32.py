"""Model the realized resolver, including its refusal to switch a distant answer."""
import numpy as np
from adv_model import geometry,normalize
from correlated_routing import agreement
from reliability import accept32

def projected(D,a,city,specific,street):
    n=len(a)
    i=np.arange(n)
    valid,s,w=geometry(D,a,city,specific,street)
    ds=D[i,s]
    dk=D[i[:,None],w]
    alt=accept32(np.column_stack([np.repeat(ds,8,axis=0),ds.ravel()]),
                 np.column_stack([dk.reshape(-1,8),np.diagonal(dk,axis1=1,axis2=2).ravel()]),
                 np.column_stack([D.reshape(-1,8),np.diagonal(D,axis1=1,axis2=2).ravel()]),
                 ds[i[:,None],w].ravel(),np.repeat(specific,8),'joint').reshape(-1,8)
    w=np.where(alt>0,np.arange(8),np.where(alt<0,s[:,None],w))
    duplicate=(D[:,:,:6]<=25).any(2)
    coded=((D[:,:,6]<=25)&city[:,None])|((D[:,:,7]<=25)&specific[:,None])
    w=np.where((ds>2500)&duplicate&~coded,s[:,None],w)
    valid[:,6]&=city
    valid[:,7]&=specific
    return valid,s,w

def forecasts(D,a,city,specific,street,prior):
    i=np.arange(len(a))
    valid,s,w=projected(D,a,city,specific,street)
    small,other,K,home,cross=agreement(D,valid)
    base=normalize(small+other)
    # Condition on V by measuring proximity to each hidden location. When the
    # hierarchy repeats the initial geocode, reduce its effective likelihood.
    novel=specific&(D[:,6,7]>25)
    likelihood=1+K[:,:,7]*np.where(novel,2.,specific*.5)[:,None]
    posterior=normalize(base*likelihood)
    # Information channel vs repeating a shared geographic error.
    echo=normalize(small*(1+home-cross))
    duplicate=np.maximum(1,(D<=25).sum(2))
    clean=normalize(K*(valid/duplicate)[:,None,:])
    weight=(.5*(1+cross-home)).clip(0,1)[:,:,None]
    mixed=weight*clean+(1-weight)*echo[:,None,:]
    rows={}
    j=i[:,None]
    close=(D[i,a][:,:6]<=25)
    tight=(close.sum(1)>=5)&city&(D[i,a,6]<=25)
    # For latent uncertain position, assume a shared uniform noise variable:
    # locations nearer the truth cannot have a lower hit probability.
    def net(tag,pi,channel,spread):
        joint=pi[:,:,None]*channel
        fixed=0.;hurt=0.;coarse=None
        for r in (1,25,200,750,2500):
            if spread:
                U=1/(1+(D/r)**2+(spread/r)**2)
            else:
                U=(D<=r)*1.
            u=(U[j,w]-U[i,s][:,None,:]).swapaxes(1,2)
            fixed=fixed+(joint*u.clip(0)).sum(1)
            hurt=hurt+(joint*(-u).clip(0)).sum(1)
            if r==2500:coarse=(joint*u).sum((1,2))
        gain=(fixed-hurt)/5
        rows[tag+'net']=gain.sum(1)
        rows[tag+'option']=gain.clip(0).sum(1)
        rows[tag+'fix']=fixed.sum(1)/5
        rows[tag+'loss']=hurt.sum(1)/5
        rows[tag+'region']=coarse
    for tag,pi,L,wid in [('raw',base,mixed,0),('post',posterior,mixed,25),('broad',posterior,mixed,200),('pure',base,clean,25),('q3',other,mixed,25),('same',small,mixed,25)]:
        net(tag,pi,L,wid)
    rows['tight']=tight
    return rows
