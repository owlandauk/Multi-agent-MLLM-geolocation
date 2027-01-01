"""Paired decomposition of changes: V following N, V on a fresh image, and N allocation."""
from split49 import *
def decompose(ds,seeds=range(900,948)):
    b=source(ds)[0];n=len(b.i)
    counts=np.zeros((4,n));authors=[]
    for seed in seeds:
        w=inputs48(ds,seed)
        q,later=backup49(ds,w)
        m=route(ds,w,q,later)
        u=route(ds,w,w.tables.one[:,0],later)
        for k in range(4):counts[k]+=(m==k).astype(int)-(u==k).astype(int)
    # Differences are scored only on observations acquired by either arm.
    assert np.all(counts.sum(0)==0)
    t=evaluation(ds)[0]
    net=np.stack([(counts[1]+counts[3])[:,None]*(t[1]-t[0]),
                  counts[2,:,None]*(t[2]-t[0]),counts[3,:,None]*(t[3]-t[1])])
    np.testing.assert_array_equal(net.sum(0),(counts[:,:,None]*t).sum(0))
    print(ds,'N, new V, followup V', (net.sum(1)/len(seeds)).round(2),
          '200 photographers',[(np.unique(b.group[x[:,2]!=0])).size for x in net],flush=True)
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','disjoint','complete'):decompose(ds)
