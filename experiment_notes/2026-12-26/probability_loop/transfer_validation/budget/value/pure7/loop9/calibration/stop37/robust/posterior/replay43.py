"""One common terminal across matched arms. Never use score arrays for routing."""
from modes43 import *

def terminal(r,guard='isolated',extra=False,power=.5):
    return pick(r,modes(r,extra),guard,power)

def summarize(ds,guard='isolated',reps=4000):
    b=source(ds)[0]
    a,u,o=outputs(ds,candidate(ds))
    xy={k:terminal(inputs43(ds,m,u[k]),guard) for k,m in a.items()}
    y={k:hits(ds,q) for k,q in xy.items()}
    y.update(five=load(ds)[3]['five'],eight=load(ds)[3]['eight'],v42=hits(ds,original(ds).p))
    keys=['five','eight','myopic','one_adv','simple','tight','v42']
    z=bootstrap(y,b.group,keys,reps=reps)
    print(ds,guard,reps,'joint',(z[:,:2]>0).all((1,2)).mean(),'single',(z[:,:2]>0).all(1).mean(0).round(3),
          'sum',[(y['plan']-y[k]).sum().item() for k in keys], 'CI',np.percentile(z[:,2:6].sum(2),[2.5,97.5],axis=0).round(1),
          'v42',(y['plan']-y['v42']).sum(0),'hits',y['plan'].sum(0),flush=True)

if __name__=='__main__':
    for guard in ['isolated','low']:
        for ds in sets[::-1]:summarize(ds,guard)
        summarize('disjoint',guard,40000)
