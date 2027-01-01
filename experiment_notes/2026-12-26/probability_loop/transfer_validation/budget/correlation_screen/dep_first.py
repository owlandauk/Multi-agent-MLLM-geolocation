"""Value of an early verification before a later cross-model check."""
import numpy as np
from adv_model import normalize

def first(D,a,city,q):
    # direct and G only
    assert D.shape[1:]==(7,7)
    i=np.arange(len(a))
    valid=D.diagonal(axis1=1,axis2=2)<1e5
    family=normalize(valid*np.array([2,1,1,0,0,0,2]))
    other=normalize(valid*np.array([0,0,0,1,1,1,0]))
    belief=normalize(family+other)
    near=D[i,a]
    g=near[:,6]
    votes=(near[:,:6]<=200)
    common=votes[:,:3].any(1)&votes[:,3:].any(1)
    weights=.5*(1/(1+(D/200)**2)+1/(1+(D/750)**2))
    home=(family[:,None,:]*weights).sum(2)
    cross=(other[:,None,:]*weights).sum(2)
    echo=normalize(family*(1+home-cross))
    spread=normalize(weights*(belief[:,None,:]))
    # A reliable draw is centered around the latent location. Under an echo,
    # observations are unrelated to the latent location given the earlier draws.
    prob=.5*(1+cross-home)
    mixed=prob[:,:,None]*spread+(1-prob[:,:,None])*echo[:,None,:]
    U=sum(1/(1+(D/r)**2) for r in (1,25,200,750,2500))/5
    stop=np.where((g<=500)&city,6,a)
    # Hierarchical queries mainly refine the chosen town. Model that locality.
    close=near<=500
    gain=U-U[i,stop,:][:,None,:]
    def outcome(obs):
        expected=(gain.swapaxes(1,2)*belief[:,:,None]*obs).sum(1)
        return (expected*close).sum(1),(expected.clip(0)*close).sum(1),expected.clip(0).sum(1)
    net,positive,allpos=outcome(mixed)
    _,pure,pureall=outcome(spread)
    mass=(echo*close).sum(1)
    region=(belief*close).sum(1)
    now=(belief*U[i,stop]).sum(1)
    chance=mass*(region-now)
    xgain=allpos-positive
    def information(obs):
        payoff=U@(belief[:,:,None]*obs)
        return payoff.max(1).sum(1)-payoff.sum(2).max(1)
    ev=information(mixed)
    distant=(g>750)
    strong=(votes.sum(1)>=3)
    results=dict(ev=ev,net=net,positive=positive,outside=-xgain,pure=pure,puredist=pure-pureall,
        chance=chance,step=net-xgain,look=positive-xgain,avoid=ev-xgain,
        mass=mass*.2,place=region*.2,coverage=region*.2-xgain, conflict=(~common)*.1,
        faronly=distant*mass*.2,unclear=(~strong)*.1,
        duplicate=-.1*(1-abs(home[i,a]-cross[i,a]))*distant,
        echo=-.2*home[i,a]*distant, cross=.2*cross[i,a]*distant,
        rare=.2*(1-home[i,a])*distant,
        ignore=-.1*((g>500)&(g<=1500)),remote=.1*(g>2500),
        guarded=chance-xgain,separate=.1*(cross[i,a]-home[i,a]),
        consensus=common*.1,stable=.1*(g<500))
    return {k+str(w):q+w*s for k,s in results.items() for w in (.5,1.,2.)}
