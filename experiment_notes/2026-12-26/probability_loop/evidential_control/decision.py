"""Online two-decision interface. Before V read only C and G. Before X use only paid outcomes."""
from nested import solve
from rescue import scores
from policy import allocate
import numpy as np

def request_v(e,quota=.90,model='nested',mode='full',alpha=1.,weight=.2,price=.003):
    if model=='nested':
        gain,prior,post,value=solve(e,mode,weight,alpha,price)
        priority=lambda p:1-p[:,0] if mode=='support' else value(p)
    elif model=='binary':
        gain,prior,post,value=scores(e,'multi',mode,weight,alpha,price)
        priority=lambda p:1-p if mode=='support' else value(p)
    else:raise ValueError(model)
    requested=allocate(gain,e.tie,np.ones(len(gain),bool),quota)
    return requested,(prior,post,priority)

def request_x(e,requested,state,outcomes,eligible,quota=.90,city_priority=True):
    """outcomes includes only requested V rows, in index order. Eligible is the supported stop gate."""
    prior,post,priority=state
    rows=np.flatnonzero(requested)
    assert outcomes.shape==rows.shape and np.all((0<=outcomes)&(outcomes<=2))
    b=prior.copy()
    b[rows]=post[rows,outcomes]
    score=priority(b)
    if city_priority:
        # Keep a city-level corroborating source ahead of coarser names. Within each
        # stratum, rank only by the conditional value of the remaining action.
        score=score+(np.ptp(score)+1)*e.city.astype(float)
    return allocate(score,e.tie,eligible,quota),b,score

