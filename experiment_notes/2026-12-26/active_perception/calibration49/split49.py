"""N-first two-step action values under a richer conditional response law."""
from after49 import *
@lru_cache(None)
def law49(ds):
    src='complete' if ds=='disjoint' else ds;block=source(src)[0];rows=[]
    for name in sets[:3]:
        if name==src:continue
        b=source(name)[0]
        keep=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        assert not np.isin(b.group[keep],block.group).any() and not np.isin(b.tie[keep],block.tie).any()
        k=np.rint(5*score_signal(b,keep)[:,2]).astype(int)
        rows.append((features(initial(b))[keep],event_n(b,keep)[keep],k))
    f,z,k=map(np.concatenate,zip(*rows))
    x=features(initial(source(ds)[0]))
    unique,index=np.unique(x,axis=0,return_inverse=True)
    def counts(a,n):
        c=np.zeros((n,8,6));np.add.at(c,(a,z,k),1)
        return c
    law=counts(np.zeros_like(z),1)/len(z)
    for col,test in zip(f.T,unique.T):
        c=counts(col,max(col.max(),test.max())+1)[test]
        law=(c+24*law)/(c.sum((1,2))[:,None,None]+24)
    return (law/law.sum(2,keepdims=True).clip(1.e-12))[index.ravel()]

def backup49(ds,w):
    # Preserve mass on coarse responses. Subdivide by size of strongest
    # specific 200 km cluster. Unseen replies use unmodified continuation.
    law=law49(ds)
    miss=law.sum(2)<1.e-7
    law=law.copy();law[miss,0]=1.
    cluster=np.arange(6)/5
    delta=cluster-(law@cluster)[:,:,None]
    p=w.p[1][:,:,None]*law
    np.testing.assert_allclose(p.sum(2),w.p[1],atol=1.e-9)
    later=w.tables.later[1][:,:,None]-.01*delta
    first=w.first[1][:,:,None]
    gross=first+np.maximum(0,later)
    expected=lower(gross.reshape(len(p),-1),p.reshape(len(p),-1),.1)
    q=expected-np.maximum(w.tables.one[:,1],0)
    return q,later

def route(ds,w,q,later):
    b=source(ds)[0];v=w.pilot
    # No V answer outside the pilot is read until all final purchases are set.
    n=take(q,~v,b.tie,CAP[ds][0]).astype(bool)
    i=b.i[n]
    z=event_n(b,n)[n]
    k=np.rint(5*score_signal(b,n)[:,2]).astype(int)
    rank=w.tables.one[:,1].copy()
    rank[n]=later[i,z,k]
    m=n+2*(v|take(rank,~v,b.tie,CAP[ds][1]-int(v.sum())).astype(bool))
    assert budget(m)==CAP[ds] and np.all(m[v]>=2)
    return m

def protocol(ds,seed):
    w=inputs48(ds,seed)
    q,later=backup49(ds,w)
    # Identical second-stage replies and terminal for the three timing controls.
    base=w.tables.one
    arms={'plan':route(ds,w,q,later),'coarse':route(ds,w,w.tables.two[:,0],later),
          'myopic':route(ds,w,base[:,0],later),'one_adv':route(ds,w,base[:,0]-np.maximum(0,base[:,1]),later)}
    arms['v47']=solve(ds,w)
    arms['static']=static(ds,w)
    return arms
if __name__=='__main__':
    for ds in sys.argv[1:] or sets:quantify(ds,protocol,seeds=range(900,948))
