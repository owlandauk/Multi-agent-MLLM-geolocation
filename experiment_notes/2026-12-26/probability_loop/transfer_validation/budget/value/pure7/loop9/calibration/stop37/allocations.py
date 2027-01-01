"""Allocation ablations for the same costed two-step world model."""
from blend_bellman import *
def ordered(b,pos,w,cap,depth,first):
    a=first
    k=3-a
    stats=w.tables
    # Buying a leaves k optional. Skipping a still permits k.
    priority=stats.one[:,a-1]
    if depth==2:
        priority=stats.two[:,a-1]-np.maximum(0.,stats.one[:,k-1])
    paid=buy(b,priority,cap[a-1]-int(a==2)*w.pilot.sum()) if a==1 else (
        w.pilot|take(priority,~w.pilot,b.tie,cap[1]-w.pilot.sum()))
    if a==1:
        z=symbols(b,pos,2,w.pilot,w.events)
        priority=priority.copy()
        priority[w.pilot]=stats.later[2][b.i[w.pilot],z[w.pilot]]
        paid=buy(b,priority,cap[0])
    z=symbols(b,pos,a,paid,w.events)
    nxt=stats.one[:,k-1].copy()
    nxt[paid]=stats.later[a][b.i[paid],z[paid]]
    last=buy(b,nxt,cap[0]) if k==1 else w.pilot|take(nxt,~w.pilot,b.tie,cap[1]-w.pilot.sum())
    return a*paid+k*last

def schedule(ds,w,frac=.4,nfrac=1.,chunk=256,price=.007,scale=.5,alpha=.5,echo=.5,seed=None):
    prices=np.array([4.412/14.1054,1.])*price
    c=combined(ds,w,prices,alpha,scale,echo,seed)
    b,pos=source(ds)
    a,o=run(ds,c,frac,price,False,nfrac,chunk)
    cap=budget(a['plan'])
    for k in (1,2):
        for d in (1,2):
            a[f'{k}-{d}']=ordered(b,pos,c,cap,d,k)
    assert all(budget(m)==cap for m in a.values())
    return a,o
if __name__=='__main__':
    data=[hybrid_world(ds) for ds in sets[:3]]
    for frac in [.3,.4,.5]:
        for price in [.003,.007,.015,.025]:
            rows=[]
            for ds,w in zip(sets,data):
                a,o=schedule(ds,w,frac=frac,price=price)
                y=score(ds,a)
                rows.append([[(y[k]-y[alt]).sum(),(y[k]-y['simple']).sum(),(y[k]-y['tight']).sum()] for k,alt in [('plan','myopic'),('1-2','1-1'),('2-2','2-1')]])
            z=np.array(rows)
            print(frac,price,'dynamic,N,V',*(z[:,j,0] for j in range(3)),'simple min',z[:,:,1].min(0),'tight min',z[:,:,2].min(0),flush=True)
