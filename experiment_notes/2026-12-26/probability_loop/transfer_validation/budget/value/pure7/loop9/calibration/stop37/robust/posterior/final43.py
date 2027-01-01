"""Exploratory spatial posterior decoder and matched-budget evaluation."""
from broad43 import refine
from pilot43 import *
from candidate_stop37 import evaluation2,cost

def decide(r,wide=True):
    p=terminal(r)
    if not wide:return p
    # Prefer preserving all 750 km and 2500 km witnesses. Bound additional
    # displacement to 25 km and never move a precise hierarchy or name answer.
    safe=next(pt for key,pt in refine(r,p,2500,25) if key=='safe')
    return np.where(protect(r)['bare'][:,None],safe,p)

def coordinates(ds,m,wide=True):
    return decide(inputs43(ds,m,retain(ds,m,.25)),wide)

def assess(ds,policy=candidate,wide=True,reps=4000):
    b=source(ds)[0]
    c=policy(ds);a,o=controls42(ds,c)
    pts={k:coordinates(ds,m,wide) for k,m in a.items()}
    y={k:hits(ds,q) for k,q in pts.items()}
    y.update(five=load(ds)[3]['five'],eight=load(ds)[3]['eight'],v42=hits(ds,original(ds).p))
    keys=['five','eight','myopic','one_adv','simple','tight','v42']
    z=bootstrap(y,b.group,keys,reps=reps)
    print(ds,policy.__name__,wide,reps,'joint',(z[:,:2]>0).all((1,2)).mean(),
          'sum',[(y['plan']-y[k]).sum().item() for k in keys],
          'v42',(y['plan']-y['v42']).sum(0),'hits',y['plan'].sum(0),
          'cost',round(100*(1-cost(a['plan'])/cost(evaluation2(ds)[3]['full'])),2),flush=True)
    if ds=='disjoint':
        print('vs8',(y['plan']-y['eight']).sum(0),'by scale',(z[:,:2]>0).all(1).mean(0).round(3),
              'vs matched',(y['plan']-y['one_adv']).sum(0),'ci',np.percentile(z[:,3].sum(1),[2.5,97.5]),flush=True)
    return y

if __name__=='__main__':
    for ds in sets[::-1]:
        for policy in [pilot43,candidate]:
            assess(ds,policy)
