"""One extra call, fixed acquisition and terminal. All inputs precede X."""
import numpy as np
from correction import prepare,payoff,forecast


def alternatives(D,a,city,specific,street,p,plan):
    z=prepare(D,a,city,specific,street)
    rewards=payoff(D,z['s'],z['w'],25)
    benefit=forecast(z,rewards)
    def change(pair):
        return (pair[:,0]-pair[:,1])/5
    delta=change(benefit)
    pure=change(forecast(z,rewards,alpha=np.ones_like(z['alpha'])))
    conservative=change(forecast(z,rewards,alpha=z['alpha']*.5))
    full=change(forecast(z,rewards,coverage=np.ones(len(a))))
    prior=change(forecast(z,rewards,belief=z['pre']))
    wide=change(forecast(z,payoff(D,z['s'],z['w'],200)))
    # Protect between-region choices if one verifier response could cross
    # a 2500 km boundary for a represented location.
    i=np.arange(len(a))
    ok=z['valid']
    d=D[i,z['s']]
    safe=((d<=750)|~ok).all(1)
    local=(d[:,6]<=1500)&city
    # Forbid changes in the ranking of scores on protected rows. The
    # matched quotas still use the common selector.
    return dict(net=plan+delta, upper=plan+pure, prior=plan+prior, gross=plan+benefit[:,0]/5,
                dense=plan+delta*safe, local=plan+delta*local, wide=plan+wide,
                cautious=plan+conservative,all_mass=plan+full, netonly=delta,
                stronger=plan+2*delta,up2=plan+2*pure)
