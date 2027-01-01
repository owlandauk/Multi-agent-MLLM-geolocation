"""One-step Bayes value under an erasure channel with frozen geometry priors."""
import numpy as np
from stopping import voi
def sensor(d,ag,city,prior,av,vg,specific,gc,vc,*,rel=.75,coarse=.5,decay=.75,scales=.5,precision=25,scheme='mass',baseline=False):
    n=np.maximum(0,(d<1e5).sum(-1)-1)
    support=(d<=200).sum(-1)
    p=(np.maximum(support-1,0)+1)/(n+2)
    dissent=city&(ag>200)
    post=p-dissent*(np.maximum(support-1,0)+2)/(6*(n+2))
    tight=city&(ag<=25)&((d<=precision).sum(-1)==6)
    # P(correct | non-erased) = rel; erased if evidence is not actionable.
    # Alternative outside the two-state model has unknown prior.
    raw=.5*(voi(post,rel)+voi(.5,rel))
    if baseline:raw=np.full_like(raw,rel-.5)
    valid=ag<1e5
    scale=1.+scales*((ag>750)*1.+(ag>2500))*valid
    # Reliability of observations when the paid hierarchy is inconsistent.
    split=specific&(vg>750)
    echo=1.-(1.-decay)*split
    if scheme=='mass':confidence=np.ones_like(p)
    elif scheme=='local':confidence=1.-.5*p
    elif scheme=='end':confidence=1.-p*(1.-p)
    elif scheme=='repeat':confidence=np.where(support==1,1.,.875)
    elif scheme=='isolated':confidence=np.where(support==1,1.,.75)
    elif scheme=='rival':confidence=.5+.5*((gc<=750).sum(1)>0)
    elif scheme=='drift':confidence=1.-.5*((d>750)&(d<1e5)).sum(1)/(n+2)
    elif scheme=='veto':confidence=np.where((av<=750)&specific,.5,1.)
    else:raise ValueError(scheme)
    eff=np.where(city,1.,coarse)*confidence*echo
    # Exact expected reduction in stopping risk for the erasure mixture.
    regional=raw*scale*eff*(~city|(ag>200))
    fine=voi(.5,rel)*p*tight
    return regional+fine+.01*(prior-4*city)
