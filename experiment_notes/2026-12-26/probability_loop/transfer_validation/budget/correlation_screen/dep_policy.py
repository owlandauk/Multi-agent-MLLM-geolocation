"""One shared scale-aware point. Use only locations already returned, not their labels."""
import numpy as np
from adv_model import geometry,normalize
from cross_final import information

def regional(D,k,city,specific):
    """Use a broader location only when supported by both families and semantic evidence."""
    i=np.arange(len(k))
    valid=D.diagonal(axis1=1,axis2=2)<1e5
    ds=D[i,k]
    ok=valid.copy()
    ok[:,9:]=False
    ok[:,6]&=city
    ok[:,7]&=specific
    ok&=(ds>200)&(ds<1e5)
    agree=D<=2500
    ok&=agree[:,:,:3].any(2)&agree[:,:,3:6].any(2)
    def votes(r):
        m=D<=r
        aux=m[:,:,6]*city[:,None]*1.+m[:,:,7]*specific[:,None]+m[:,:,8]+m[:,:,9:].mean(2)
        return m[:,:,:6].sum(2)+.5*aux,aux
    coarse,g=votes(2500)
    fine,h=votes(200)
    mid,u=votes(750)
    aux=g+h+u
    val=coarse+.1*(fine+mid)
    ok&=(aux>=aux[i,k,None])&(val>val[i,k,None]+1)&(coarse>coarse[i,k,None])
    a=np.where(ok,val,-1e5).argmax(1)
    return np.where(ok[i,a],a,k)

def changes(E,a,city,specific,street,p):
    """Prior over a location and conditional probability of an echoed observation."""
    i=np.arange(len(a))
    valid,s,w=geometry(E,a,city,specific,street)
    z=E[i,a]
    s7=(z[:,:3]<=200).sum(1)
    s3=(z[:,3:6]<=200).sum(1)
    gap=(z[:,6]>200)
    weight=valid.astype(float)
    weight[:,6]*=city
    weight[:,7]*=specific
    direct=weight[:,:6]
    q7=normalize(weight*[2,1,1,0,0,0,1,1])
    q3=normalize(weight*[0,0,0,1,1,1,0,0])
    mu=normalize(q7+q3)
    like=sum(1/(1+(E/r)**2) for r in (200,750))*.5
    obs=normalize(like*mu[:,None,:])
    # Channels describing shared family error or a genuinely informative observation.
    y7=(like*q7[:,None,:]).sum(2)
    y3=(like*q3[:,None,:]).sum(2)
    shared=normalize(q7*(1+y7-y3))
    L=(.5*(1+y3-y7)).clip(0,1)
    mixture=L[:,:,None]*obs+(1-L[:,:,None])*shared[:,None,:]
    utility=sum(1/(1+(E/r)**2) for r in (1,25,200,750,2500))/5
    delta=utility[i[:,None],w]-utility[i,s][:,None,:]
    reward=delta.swapaxes(1,2)
    # Marginal benefit of accepting a simulated observation with actual option to stay.
    def value(channel,r=reward):
        forward=(mu[:,:,None]*channel*r).sum(1)
        return forward.sum(1),np.maximum(0,forward).sum(1)
    signal,up=value(obs)
    echo,_=value(shared[:,None,:])
    net,pos=value(mixture)
    broad=(E<=2500)*1.
    coarse,best=value(mixture,(broad[i[:,None],w]-broad[i,s,None,:]).swapaxes(1,2))
    q=information(z[:,:6],z[:,6],city,E[:,6,:6],p,'pivot')
    total=s7+s3
    common=(s7>0)&(s3>0)
    conf=(common.astype(float)+(total>=4))*.5
    # Risk of the stop point at each radius, discounting the shared family.
    def mass(radius):
        return ((E[i,s]<=radius)*mu).sum(1)
    tight=(z[:,:6].max(1)<=25)&city&(z[:,6]<=25)
    base=dict(signal=signal,net=net,echo=echo,up=up,pos=pos,coarse=coarse,best=best)
    base['mixed']=net+coarse*.5
    base['loss']=net-pos
    base['correlated']=net+conf*signal
    base['disagree']=pos+(1-conf)*echo
    base['risk']=pos+coarse-best
    base['credible']=pos+.5*best+conf*net
    return base,dict(anchor=z,city=city,ag=z[:,6],s7=s7,s3=s3,common=common,n=total,conf=conf,v=specific,
        tight=tight,m1=mass(1),m25=mass(25),m2=mass(200),m7=mass(750),m25h=mass(2500),q=q,prior=p)
