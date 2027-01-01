"""Estimate geographic overproduction of unsupported guesses from author-disjoint donors."""
from mixfive53 import *
from scipy.spatial import cKDTree

@lru_cache(None)
def geographic(ds):
    excl='complete' if ds=='disjoint' else ds
    block=source(excl)[0];db=metadata()
    blocked={row['id'] for row in db[excl].values()}
    pos=[];neg=[]
    for src in sets[:3]:
        if src==excl:continue
        b=source(src)[0];ids=np.array([db[src][k]['id'] for k in b.tie])
        keep=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group)|np.isin(ids,list(blocked)))
        assert not np.isin(b.group[keep],block.group).any() and not np.isin(ids[keep],list(blocked)).any()
        x=b.P[keep,1:6];d=b.D[keep,1:6,1:6];g=b.D[keep,1:6,6]
        supp=(d<=200).sum(2)
        for out,valid in [(pos,(supp>=3)&(g<=200)),(neg,(supp==1)&(g>200))]:
            ok=valid&np.isfinite(x).all(2)
            sel=ok.any(1);j=ok.argmax(1)
            pts=x[sel,j[sel]]
            # One episode per photographer per side.
            _,first=np.unique(b.group[keep][sel],return_index=True)
            out.append(pts[first])
    return [cKDTree(unit(np.concatenate(t))) for t in (pos,neg)]

def lift(ds,pts):
    trees=geographic(ds)
    x=unit(np.nan_to_num(pts).reshape(-1,2))
    loc,ix=np.unique(x.round(5),axis=0,return_inverse=True)
    profiles=[]
    for r in [200,750,2500]:
        n=[t.query_ball_point(loc,2*np.sin(.5*r/6371),return_length=True) for t in trees]
        # Smooth likelihood ratio toward neutral for a low-count region.
        scale=min(t.n for t in trees)
        ratio=(8+n[0]*scale/trees[0].n)/(8+n[1]*scale/trees[1].n)
        profiles.append(np.log(ratio)[ix.ravel()].reshape(pts.shape[:-1]))
    return np.stack(profiles,2)

def options(ds,o):
    x=o.pts; loc=np.where(np.isfinite(o.loc),o.loc,o.geo)
    dist=geo(x,loc); y=np.where((dist<=200)[:,:,None],loc,x)
    q=np.concatenate([o.med[:,None],y],1)
    d=np.nan_to_num(geo(q[:,:,None],x[:,None]),nan=1.e7)
    a=np.nan_to_num(geo(q[:,:,None],y[:,None]),nan=1.e7)
    ok=np.isfinite(x[:,:,0]);choices=np.isfinite(q[:,:,0])
    w=np.where(np.isfinite(dist),.5+.5/(1+(dist/200)**2),.75)*ok
    kernel=sum(1/(1+(a/h)**4) for h in RADII[1:])
    wide=(d<=2500).sum(2);mid=(d<=750).sum(2)
    span=(wide>=wide[:,:1])&(mid>=mid[:,:1])
    logit=lift(ds,x)
    for name,p in [('counts',w),('regional',w*np.exp(.5*logit.mean(2))),('broad',w*np.exp(.5*logit[:,:,2])),
                   ('local',w*np.exp(.5*logit[:,:,0]))]:
        val=(kernel*p[:,None]).sum(2)
        for tag,keep in [('keep',span),('open',True)]:
            i=np.where(keep&choices,val,-1.).argmax(1)
            yield name+tag,q[o.i,i]

def compare(ds,cols):
    o=mixed(ds,cols)
    q=dict(options(ds,o))
    np.testing.assert_allclose(q['countskeep'],dict(cap(o))['counts'],equal_nan=True)
    y=hits(ds,q['countskeep']);ref=load(ds)[3]
    print(ds,cols,'vs8', (y-ref['eight']).sum(0),flush=True)
    for k,p in q.items():
        d=hits(ds,p)-y
        if d.any():print(k,d.sum(0),flush=True)
if __name__=='__main__':
    for ds in sets:
        for cols in [(1,2,3,4,5),(1,2,3,4,6)]:compare(ds,cols)
