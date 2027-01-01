"""Label-free reliability adaptation of address continuation values."""
from marginal import *
def plan(ds,seed=None,scale=.05,depth_model='gated'):
    paid=sample(ds,seed,mode='all')
    rate=estimate(ds,paid,'lower')
    c=initial_model(ds,paid,rate)
    expertise=max(2*rate-1,0)**2
    # Value of an adaptive V follow-up after N. The HD cohort is a weak
    # surrogate and its incremental signal is risky for unreliable geocoding.
    if depth_model=='none':return reprice(c,np.zeros(2))
    if depth_model=='full':expertise=1.
    return policy(ds,c,scale=scale*expertise,direction=1,center=True)
