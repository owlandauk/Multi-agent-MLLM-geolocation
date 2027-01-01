"""Estimate local landmark specificity from repeated coordinate templates across unrelated authors."""
from signal52 import *
from scipy.spatial import cKDTree

@lru_cache(None)
def anchors(ds):
    excl='complete' if ds=='disjoint' else ds
    block=source(excl)[0]
    points=[]
    for src in sets[:3]:
        if src==excl:continue
        b=source(src)[0]
        ok=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        assert not np.isin(b.tie[ok],block.tie).any() and not np.isin(b.group[ok],block.group).any()
        points.append(b.P[ok,:6].reshape(-1,2))
    arr=np.vstack(points)
    return cKDTree(unit(arr[np.isfinite(arr).all(1)]))

def street(ds):
    b=source(ds)[0];pt=b.P[b.i,b.a]
    valid=np.isfinite(pt).all(1)
    repeated=np.zeros(len(pt))
    repeated[valid]=anchors(ds).query_ball_point(unit(pt[valid]),.1/6371.,return_length=True)
    town=distance(pt)
    geocode=b.D[b.i,b.a,6]
    return np.column_stack([repeated>=3,town<=1,geocode<=1,repeated>0])

def diag(ds):
    b=source(ds)[0];g=modes(b)
    w=inputs48(ds,1200);r=route(ds,w,K)['plan']
    t=table50(ds)[0];h=t[r%2,b.i];v=t[(r%2)+2,b.i]
    print(ds,'tight cluster: n, initial 1km hits, net1, net25, net200')
    for key,cond in zip(['repeat','town','geocode','duplicate'],street(ds).T):
        data=[]
        for flag in [True,False]:
            ix=(cond==flag)&(g==0)
            data.append([int(ix.sum()),int(h[ix,0].sum()),*(v[ix]-h[ix]).sum(0)[:3].tolist()])
        print(key,data,flush=True)
if __name__=='__main__':
    for ds in sets:diag(ds)
