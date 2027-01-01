"""Stress-test changing V pilot sets while holding total counts fixed."""
from replay43 import *
from conservative42 import retain

def branch(ds,m,kind='isolated'):
    used=retain(ds,m,.25)
    r=inputs43(ds,m,used)
    return terminal(r,kind)

@lru_cache(maxsize=6)
def htable(ds,guard='isolated'):
    # Terminal depends only on the paid mask. Cache separately for scoring only.
    b=source(ds)[0]
    coords=np.stack([branch(ds,np.full(len(b.i),j),guard) for j in range(4)])
    return np.stack([hits(ds,p) for p in coords])

def measure(ds,c,guard='isolated',reps=0):
    b=source(ds)[0]
    a,o=controls42(ds,c)
    h=htable(ds,guard)
    y={k:h[m,b.i] for k,m in a.items()}
    y.update(five=load(ds)[3]['five'],eight=load(ds)[3]['eight'])
    keys=['five','eight','myopic','one_adv','simple','tight']
    d=np.stack([(y['plan']-y[k]).sum(0) for k in keys])
    if not reps:return d,np.nan
    z=bootstrap(y,b.group,keys[:2],reps=reps)
    return d,(z>0).all((1,2)).mean()

def stress(ds,strategy=candidate,n=12):
    d,rates=map(np.stack,zip(*(measure(ds,strategy(ds,seed),reps=4000 if ds=='disjoint' else 0) for seed in range(n))))
    print(ds,'net',d.sum(2).mean(0).round(2),'wins',(d.sum(2)>0).sum(0),'vs8',d[:,1].mean(0).round(1),'joint',np.round([min(rates),np.median(rates),max(rates)],4) if ds=='disjoint' else '',flush=True)
if __name__=='__main__':
    for ds in sets[::-1]:stress(ds)
