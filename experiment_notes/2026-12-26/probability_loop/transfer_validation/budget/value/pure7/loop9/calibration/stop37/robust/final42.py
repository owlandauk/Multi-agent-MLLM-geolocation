"""Exploratory V42 candidate, using fixed counts from V37 adaptive replay."""
from conservative42 import *
from blend_bellman import combined
from candidate_stop37 import evaluation2

def candidate(ds,seed=None,**kwargs):
    return robust_c(ds,seed=seed,name=1.,hierarchy=-.5,revisit=-.5,**kwargs)

def outputs(ds,c):
    paid,order=controls42(ds,c)
    used={k:retain(ds,m,.25) for k,m in paid.items()}
    for k,m in paid.items():
        assert budget(m)==CAP[ds] and ((used[k]&m)==used[k]).all()
    return paid,used,order

def evaluate42(ds,seeds=12):
    b=source(ds)[0]
    c=candidate(ds)
    a,u,o=outputs(ds,c)
    nominal=combined(ds,world42(ds),PRICES,.5,.5,.5)
    u['previous']=allocate(ds,nominal)[0]['plan']
    for key,kw in [('noShared',dict(shared=0)),('noRobust',dict(eps=0)),('noShrink',dict(shrink=1.))]:
        m=allocate(ds,candidate(ds,**kw))[0]['plan']
        u[key]=retain(ds,m,.25)
    y=score(ds,u)
    keys=['five','eight','myopic','one_adv','simple','tight','previous','noShared','noRobust','noShrink']
    z=bootstrap(y,b.group,keys)
    m=a['plan']
    print(ds,'saving',round(100*(1-cost(m)/cost(evaluation2(ds)[3]['full'])),2),
          'joint',np.mean((z[:,:2]>0).all((1,2))), 'per radius',np.mean((z[:,:2]>0).all(1),0).round(3))
    print('gain %, nominal conservative actual',np.round(np.array([predicted(b,nominal,m,o).mean(),
          predicted(b,c,m,o,c.prices).mean(),(y['plan']-y['stop']).mean()])*100,3))
    print('net',keys,[(y['plan']-y[k]).sum().item() for k in keys])
    for j in [2,3,5]:
        diff=y['plan']-y[keys[j]]
        totals=z[:,j].sum(1)
        print(keys[j],diff.sum(0),'CI',np.percentile(totals,[2.5,97.5]),'net win',(totals>0).mean(),flush=True)
    truth=load(ds)[2]
    print('unrecoverable vs 8B',((y['eight']>0)&~(truth>0).any(0)).sum(0),'total',((y['eight']>0)&(y['plan']==0)).sum(0))
    alt=[]
    for seed in range(seeds):
        _,used,_=outputs(ds,candidate(ds,seed))
        t=score(ds,used)
        alt.append([(t['plan']-t[k]).sum(0) for k in keys[:6]])
    if seeds:
        d=np.stack(alt)
        print('pilot',seeds,'wins',(d.sum(2)>0).sum(0),'net',d.sum(2).mean(0).round(2),flush=True)

if __name__=='__main__':
    for ds in sets:evaluate42(ds)
