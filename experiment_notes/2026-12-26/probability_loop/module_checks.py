"""Synthetic checks of the repository modules. No model backend calls."""
from pathlib import Path
import numpy as np
import sys, json, os, math
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]/'cvhci/geo_pipeline'))
from modules import sl, dst, pomdp

def native():
    # Keep sampling identical when disabling only the shrinkage.
    ratings=['Rating: %d Confidence: 0.7'%x for x in [5,5,5,2,2]]
    weight=sl.SLModule(None)
    low=weight._reduce(ratings,True)
    high=weight._reduce(ratings,False)
    assert 1<low<high
    assert np.isclose(sl.SLModule(None,uncertainty_penalty=0)._reduce(ratings,True),high)
    a={'A':2.,'B':.5,'C':.5}
    b={'A':.5,'B':2.,'C':.5}
    c={'A':.5,'B':.5,'C':2.}
    conflict=[dst._evidence_conflict(v) for v in ([a,b],[a,b,c])]
    assert conflict[0]==.5 and conflict[1]>.5
    agent=pomdp.POMDPModule(None)
    pomdp.POMDP_REWARD_MODE='entropy'
    pomdp.POMDP_ACTION_COST=0.
    pomdp.POMDP_OBS_SMOOTHING=.25
    prior={'A':.58,'B':.42}
    obs=[pomdp._rating_distribution(['Rating: %d'%v for v in x]) for x in [[5,5,5],[4,5,5]]]
    approx=[];true=[]
    for table in (dict(zip(prior,obs)),dict(zip(prior,obs[::-1]))):
        approx.append(agent._expected_information_gain(prior,table))
        tot=0.
        for r in range(1,6):
            prob,after=agent._belief_after_observation(prior,table,r)
            tot+=prob*(pomdp._entropy(prior)-pomdp._entropy(after))
        true.append(tot)
    assert np.argmax(true)!=np.argmax(approx)
    return dict(SL_same_5=[low,high],DST_conflict=conflict,repo_clipped_EIG=approx,EIG=true)

def noise_experiment():
    # Exact null: both locations emit the same noisy middle ratings. No information.
    p=np.asarray([.1,.8,.1])
    counts=np.array([[i,j,3-i-j] for i in range(4) for j in range(4-i)])
    prob=np.array([6*math.prod(p[k]**n/math.factorial(n) for k,n in enumerate(x)) for x in counts])
    dist=(np.pad(counts,((0,0),(1,1)))+.25)/4.25
    def h(x):return -(x*np.log(x)).sum(-1)
    info=h((dist[:,None,:]+dist[None,:,:])/2)-(h(dist)[:,None]+h(dist)[None,:])/2
    joint=np.outer(prob,prob).ravel()
    ix=np.argsort(info.ravel())
    cdf=np.cumsum(joint[ix])
    assert abs(cdf[-1]-1)<1e-10
    return {str(k):float(np.diff(np.r_[0.,cdf**k])@info.ravel()[ix]) for k in (1,2,6)}

if __name__=='__main__':
    data=dict(repository=native(),false_gain_under_null=noise_experiment())
    print(data)
    (here/'module_checks.json').write_text(json.dumps(data,indent=2))

