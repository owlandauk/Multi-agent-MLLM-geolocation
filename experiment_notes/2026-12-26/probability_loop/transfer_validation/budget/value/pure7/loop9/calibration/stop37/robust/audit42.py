"""Fixed-budget comparisons, controlling for ranking and terminal choice."""
from stress42 import *
from blend_bellman import combined
from candidate_stop37 import evaluation2

def audit(ds,policy=primary):
    b=source(ds)[0]
    c=policy(ds)
    a,o=controls42(ds,c)
    nominal=combined(ds,world42(ds),PRICES,.5,.5,.5)
    a['prev']=allocate(ds,nominal)[0]['plan']
    for key,kw in [('noShared',dict(shared=0)),('noRobust',dict(eps=0)),('noShrink',dict(shrink=1.))]:
        a[key]=allocate(ds,policy(ds,**kw))[0]['plan']
    toggles={}
    for tag in ['01','10','00']:
        toggles[tag]=allocate(ds,policy(ds,sl=tag[0]=='1',dst=tag[1]=='1'))[0]['plan']
    y=score(ds,a)
    truth=load(ds)[0]
    with np.load(F37/ds/'arms.npz') as z:
        for tag,m in toggles.items():
            assert budget(m)==CAP[ds]
            y[tag]=truth.hit[b.i,z['t'+tag+'1'][m,b.i]]
        y['C11matched']=truth.hit[b.i,z['tC11'][a['plan'],b.i]]
    keys=['five','eight','myopic','one_adv','simple','tight','prev','01','10','00','C11matched','noShared','noRobust','noShrink']
    z=bootstrap(y,b.group,keys)
    m=a['plan']
    print(ds,len(m),budget(m),'saving',round(100*(1-cost(m)/cost(evaluation2(ds)[3]['full'])),2),
          'joint',np.mean((z[:,:2]>0).all((1,2))), 'per radius',np.mean((z[:,:2]>0).all(1),0).round(3))
    print('gain %, nominal conservative actual on same plan',np.round(np.array([predicted(b,nominal,m,o).mean(),
          predicted(b,c,m,o,c.prices).mean(),(y['plan']-y['stop']).mean()])*100,3))
    print('net',keys,[(y['plan']-y[k]).sum().item() for k in keys])
    for j,k in enumerate(keys[1:6],1):
        diff=y['plan']-y[k]
        totals=z[:,j].sum(1)
        print(k,diff.sum(0),'+/-',(diff>0).sum(),(diff<0).sum(),'CI',np.percentile(totals,[2.5,97.5]),'net win',(totals>0).mean(),flush=True)
if __name__=='__main__':
    for ds in sets:audit(ds)
