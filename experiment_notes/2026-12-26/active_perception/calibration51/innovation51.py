"""Decompose second-stage rewards into prior level and reply innovation."""
from frontier51 import *
from robust42 import lower
def options(ds,w):
    n,v=w.tables.one.T
    z=w.tables.later[1];p=w.p[1];h=w.first[1]
    expected=(z*p).sum(1,keepdims=True)
    shift=z-expected
    flat=np.broadcast_to(v[:,None],z.shape)
    yield 'v50',w.tables.two[:,0],z
    yield 'priorOnly',w.tables.two[:,0],flat
    yield 'meanOnly',w.tables.two[:,0],np.broadcast_to(expected,z.shape)
    for name,later in [('innov',flat+shift),('risk',np.minimum(flat,expected)+shift),
                       ('pool',.5*(flat+z))]:
        q=lower(h+np.maximum(0,later),p,.1)-np.maximum(v,0)
        yield name,q,later
        yield name+'Post',w.tables.two[:,0],later
def run(ds,w,score,later,k):
    b=source(ds)[0];v=w.pilot;cn,cv=quotas(ds,k)
    n=top(score,~v,b,cn)
    i=b.i[n];z=event_n(b,n)[n]
    rank=w.tables.one[:,1].copy()
    rank[n]=later[i,z]
    m=n.astype(int)+2*(v|top(rank,~v,b,cv-int(v.sum())))
    assert budget(m)==(cn,cv) and (m[v]>=2).all()
    return m
def screen(ds,seeds=range(5)):
    b=source(ds)[0];t=table50(ds)[0];raw=[];caps=[(100,100),(100,75)]
    for seed in seeds:
        w=inputs48(ds,seed)
        masks={(k,tag):run(ds,w,q,v,k) for tag,q,v in options(ds,w) for k in caps}
        masks.update({(k,'static'):route(ds,w,k)['static'] for k in caps})
        raw.append({(k,tag):(t[m,b.i]-t[masks[k,'v50'],b.i]).sum(0) for (k,tag),m in masks.items()})
    for k in caps:
        print(ds,k,'vs V50',[(t,round(float(np.mean([d[k,t].sum() for d in raw])),1)) for kk,t in raw[0] if k==kk],flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
