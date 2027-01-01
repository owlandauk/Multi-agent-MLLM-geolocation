"""One-step value of a hypothetical 32B observation, conditional on paid 7B signals."""
import numpy as np
from stopping import voi

def forecast(d,ag,city,prior,av,vg,specific,gc,vc,mode='channel',precision=25,weight=1.,coarse=.5,decay=1.,bonus=0.):
    # distances from medoid to direct set, G, V. V distances masked if skipped.
    n=np.maximum(0,(d<1e5).sum(-1)-1)
    support=(d<=200).sum(-1)
    p=(np.maximum(support-1,0)+1)/(n+2)
    dissent=city&(ag>200)
    post=p-dissent*(np.maximum(support-1,0)+2)/(6*(n+2))
    tight=city&(ag<=25)&((d<=precision).sum(-1)==6)
    resolved=city&(ag<=200)
    # Under diffuse evidence the verifier can resolve multiple distinct rivals.
    # SL support mass modulates confidence that the observation is diagnostic.
    val=.5*voi(.5)+.5*voi(post)
    close=(gc<=200).sum(-1)
    far=(d>750).sum(-1)
    agree=(vg<=750)&specific
    scale=1.+.25*((ag>750)*1.+(ag>2500))
    if mode=='channel':
        # Include possibility that the alternative is outside both hypotheses.
        # Marginalize an uninformative outcome when X echoes existing evidence.
        ambiguity=np.minimum(1.,(n+2-support)/(n+2))
        value=(.5+.5*ambiguity)*(.125+.5*voi(.25+.5*post))
    elif mode=='change':
        value=.25*(1-p+.25)
    elif mode=='model':
        value=val
    elif mode=='flat':
        value=np.full_like(p,.2)
    elif mode=='symmetric':
        value=voi(.25+.5*post,.9)
    elif mode=='alternative':
        value=.25*(1-p+p*p)
    elif mode=='extreme':
        value=.25*(1-np.minimum(p,1.-p))
    else: raise KeyError(mode)
    value*=np.where(dissent,1.,coarse)
    value*=np.where(specific&~agree,decay,1.)
    value*=np.where(agree,1.+bonus,1.)
    value*=1.+(scale-1.)*weight
    value=np.where(resolved,0.,value)
    return np.where(tight,.4,value)+.01*(prior-4*city)
