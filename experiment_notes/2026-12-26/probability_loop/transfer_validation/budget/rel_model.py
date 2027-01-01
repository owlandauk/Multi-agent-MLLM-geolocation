"""Candidate verifier channels. Only the six coordinates, G and paid V are visible."""
import numpy as np
from adv_model import geometry,normalize,routes,R
from reliability import accept32

def channels(D,a,city,specific,street,prior):
    i=np.arange(len(a))
    base=routes(D,a,city,specific,street,prior)
    valid,s,w=geometry(D,a,city,specific,street)
    # The same action guard is used in each simulated response.
    ds=D[i,s]
    dk=D[i[:,None],w]
    dist=ds[i[:,None],w]
    dx=D.reshape(-1,8)
    alt=accept32(np.column_stack([np.repeat(ds,8,axis=0),ds.ravel()]),
                 np.column_stack([dk.reshape(-1,8),np.diagonal(dk,axis1=1,axis2=2).ravel()]),
                 np.column_stack([dx,np.diagonal(D,axis1=1,axis2=2).ravel()]),
                 dist.ravel(),np.repeat(specific,8),'joint').reshape(-1,8)
    w=np.where(alt>0,np.arange(8),np.where(alt<0,s[:,None],w))
    # Prior mass, conditional measurement model and change in utility.
    weight=np.array([1.,1.,1.,1.,1.,1.,.5,.5])*valid
    weight[:,6]*=city
    weight[:,7]*=specific
    mu=normalize(weight)
    expert=normalize(weight*np.array([2,1,1,1,1,1,2,1]))
    q7=normalize(weight*np.array([2,1,1,0,0,0,2,1]))
    q3=normalize(weight*np.array([0,0,0,1,1,1,0,0]))
    U=sum(1/(1+(D/r)**2) for r in R)/5.
    diff=U[i[:,None],w]-U[i,s][:,None,:]
    like=.5*(1/(1+(D/200)**2)+1/(1+(D/750)**2))
    clean=normalize(like*expert[:,None,:])
    # Probability of agreement due to a shared 7B mode vs independent family support.
    cross=(like[:,:,:]*q3[:,None,:]).sum(2)
    same=(like*q7[:,None,:]).sum(2)
    evidence=normalize(2*expert+q7)
    da=D[i,a,:6]
    tight=(da<=200)
    count=tight.sum(1)
    common=tight[:,:3].any(1)&tight[:,3:].any(1)
    majority=(count>=4)
    conf=(majority.astype(float)+common)*.5
    strength=1+conf
    dot=lambda obs:(mu[:,:,None]*obs*diff.swapaxes(1,2)).sum((1,2))
    signal=dot(clean)
    signals=dict(base=base['pivot'])
    for tag,rep in [('uniform',expert),('prior',evidence),('family7',q7),('family3',q3),
                    ('shared',normalize((.25+same)*expert)),('unverified',normalize((.25+same-cross).clip(.05)*q7)),
                    ('novel',normalize((.25+cross)*expert)),('consensus',normalize((.1+same*cross)*expert))]:
        echo=dot(rep[:,None,:])
        signals[tag]=base['pivot']+2*conf*signal+(1-conf)*(.25*signal+.75*echo)
    # For each hidden location, transition between the two channels based on
    # likelihood of replication there. Normalize over possible observations.
    for tag,rho in [('match',(.25+.75*cross)),('indep',(.5+.5*(cross-same))),
                    ('weak',(.25+.75*(1.-same))),('strong',(.25+.75*same)),('dual',.25+.75*np.minimum(same,cross))]:
        obs=rho[:,:,None]*clean+(1-rho[:,:,None])*q7[:,None,:]
        signals[tag]=base['pivot']+strength*dot(obs)
    # Marginalize an uncertain correct-vs-echo channel separately per outcome.
    for tag,rel in [('prior7',.5+.5*(cross-same)),('bayes',(.05+cross)/(.1+cross+same)),
                    ('agree',.25+.75*cross),('anti',1-.75*same),('agree7',.25+.75*same)]:
        obs=normalize(rel[:,None,:]*clean+(1-rel[:,None,:])*q7[:,None,:])
        signals[tag]=base['pivot']+strength*dot(obs)
    # Condition dependence on the regime visible *before* X.
    # A specific city allows a local likelihood; coarse evidence makes
    # a duplicate more plausible. Do not query demographics or IDs.
    alt=signals['indep']
    conservative=signals['consensus']
    for name,m in dict(city=city,ag=D[i,a,6]<=1500,coarse=~city,remote=D[i,a,6]>1500,
                         consistent=common,divided=~common,majority=majority,split=~majority,
                         inactive=~specific,specific=specific,street=street,weak=~common&~majority,
                         near=D[i,a,6]<=500,mid=(D[i,a,6]>500)&(D[i,a,6]<=1500)).items():
        signals['if_'+name]=np.where(m,alt,conservative)
    signals['blend']=.5*(alt+conservative)
    signals['optimist']=np.maximum(alt,conservative)
    signals['robust']=np.minimum(alt,conservative)
    signals['steer']=np.where(majority,signals['strong'],conservative)
    # Expected number of 2500 km boundary crossings when the verifier
    # follows the 7B family, averaging over Q3-supported hidden locations.
    agree=normalize((.1+same*cross)*expert)
    mixed=2*conf[:,None,None]*clean+(1-conf[:,None,None])*(.25*clean+.75*agree[:,None,:])
    for name,r in [('region',2500.),('nation',750.),('city',200.)]:
        threshold=(D<=r).astype(float)
        utility=threshold[i[:,None],w]-threshold[i,s][:,None,:]
        for tag,hyp in [('q3',q3),('both',mu)]:
            delta=(hyp[:,:,None]*mixed*utility.swapaxes(1,2))
            downside=np.minimum(delta,0.).sum((1,2))
            reward=delta.sum((1,2))
            signals[name+tag+'risk']=conservative+downside
            signals[name+tag+'gain']=conservative+reward
            signals[name+tag+'opp']=conservative+reward-downside
    for who in ('q3','both'):
        for what in ('risk','gain'):
            coarse=signals['region'+who+what]-conservative
            fine=signals['citybothopp']-conservative
            for scale in (.25,.5,1.):
                signals['utility'+who+what+str(scale)]=conservative+scale*(coarse+fine)
    boost=signals['utilityq3gain0.5']-conservative
    for name,m in dict(city=city,ag=D[i,a,6]<=1500,coarse=~city,remote=D[i,a,6]>1500,
                         consistent=common,divided=~common,majority=majority,split=~majority,
                         inactive=~specific,specific=specific,street=street,weak=~common&~majority,
                         near=D[i,a,6]<=500,mid=(D[i,a,6]>500)&(D[i,a,6]<=1500)).items():
        signals['gain_'+name]=conservative+boost*m
    return dict(**base,**signals)

