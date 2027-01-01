"""Post-hoc routing ceilings. Never return decisions or candidate indices."""
from validate52 import *

def upper(ds,m):
    b=source(ds)[0];t=table50(ds)[0]
    n=(m&1)>0;v=m>=2
    # Hold the first-stage N and the non-N V slots fixed.
    d=t[3,n]-t[1,n]
    k=int(v[n].sum())
    def best(x,count):
        return np.sort(x,axis=0)[len(x)-count:].sum(0)
    def headroom(x):
        return best(x,k)-x[v[n]].sum(0)
    return np.r_[k,headroom(d),headroom(d.sum(1)),(d[:,2]>0).sum(),
                 (d[v[n],2]>0).sum(),(d[v[n],2]<0).sum()]
def report(ds):
    masks=[allocate(ds,inputs48(ds,s))['plan'] for s in range(1600,1648)]
    stats=np.stack([upper(ds,m) for m in masks])
    print(ds,'k, scale gaps, sum gap, 200 possible actual harm',stats.mean(0).round(2),
          'no-slots',int((stats[:,0]==0).sum()),'no-gain-200',int((stats[:,3]==0).sum()),flush=True)
if __name__=='__main__':
    for ds in sets:report(ds)
