"""Generate spherical cap intersections using only paid geolocation witnesses."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'calibration48'))
from recourse48 import *
from envelope42 import unit,toward
from scipy.special import expit

def point(z):
    return np.rad2deg(np.stack([np.arctan2(z[:,2],np.hypot(z[:,0],z[:,1])),np.arctan2(z[:,1],z[:,0])],1))

def circles(left,right,a,b):
    # Intersection of two small circles with unit sphere, made numerically
    # stable by using an orthonormal basis instead of inverting a Gram matrix.
    x=unit(left);y=unit(right)
    ab=np.cross(x,y);sin=np.linalg.norm(ab,axis=1)
    n=ab/sin[:,None].clip(1e-14)
    v=np.cross(n,x)
    ca=np.cos(a/6371);cb=np.cos(b/6371)
    u=(cb-ca*(x*y).sum(1))/sin.clip(1e-14)
    h2=np.sin(a/6371)**2-u*u
    valid=(h2>0)&(sin>1e-10)
    p=ca[:,None]*x+u[:,None]*v
    dh=n*np.sqrt(np.maximum(h2[:,None],0))
    return valid,point(p+dh),point(p-dh)

def offers(old,x,d):
    # First corners of reachable 200, 750 and 2500 km caps. Include a small
    # interior slack to avoid winning by a numerical boundary coincidence.
    limit=200.
    rads=np.array([25.,200.,750.,2500.])
    radii=rads-[2.,15.,25.,50.]
    hit=np.isfinite(d)
    row,j,k=np.where(hit[:,:,None]&(np.abs(d[:,:,None]-rads)<limit))
    outside=d[row,j]>rads[k]
    dest=x[row,j]
    row0=row[outside]
    dist=d[row0,j[outside]]
    amount=np.minimum(dist-radii[k[outside]],limit)
    yield row0,toward(old[row0],dest[outside],amount/dist)
    yield row0,toward(old[row0],dest[outside],np.minimum(22.,amount)/dist)
    # Candidate intersections with at least one uncovered 200 km hypothesis.
    count=np.bincount(row,minlength=len(old));offset=np.cumsum(count)-count
    first=np.flatnonzero(outside&(k==1))
    u=np.repeat(first,count[row[first]])
    block=np.repeat(np.cumsum(count[row[first]])-count[row[first]],count[row[first]])
    v=offset[row[u]]+np.arange(len(u))-block
    keep=(j[u]!=j[v])&(~outside[v]|(k[v]!=1)|(v>u))
    u=u[keep];v=v[keep]
    valid,p,q=circles(dest[u],dest[v],radii[k[u]],radii[k[v]])
    for proposal in (p,q):
        ok=valid&(geo(proposal,old[row[u]])<=limit)
        yield row[u[ok]],proposal[ok]

def find(s,old):
    x=s.x.copy();w=s.weights.copy()
    # Exclude unlocalized country fallbacks. Preserve all supported local modes.
    w[:,12:19]*=s.r.s.spec[:,[6,9,10,11,12,13,7]]
    for sl in s.fam:w[:,sl]/=w[:,sl].sum(1,keepdims=True).clip(1)
    x[w<=0]=np.nan
    d=geo(old[:,None],x)
    row,q=map(np.concatenate,zip(*offers(old,x,d)))
    shift=geo(old[row],q)
    y=np.nan_to_num(geo(q[:,None],x[row]),nan=1.e7)
    before=np.nan_to_num(d[row],nan=1.e7)
    def score(r,sd):
        delta=expit((r-y)/sd)-expit((r-before)/sd)
        return (delta*w[row]).sum(1)
    def keep(r):return ~((y>r)&(before<=r)).any(1)
    net=2*score(200,24)+score(750,60)+score(2500,120)
    safe=keep(200)&keep(750)&keep(2500)&keep(25)
    precise=(w[:,12:]>0)&(d[:,12:]<=25)
    blank=~precise.any(1)
    benefit=(net>0)&safe&(shift>0)
    # Tie break by minimal displacement and then fixed proposal order.
    utility=net-.05*shift/200
    for name,gate in [('all',keep(1)),('weak',blank[row]),('near',blank[row]&(shift<=25)),('isolated',blank[row]&(shift<=25)&keep(1))]:
        good=benefit&gate
        best=np.zeros(len(old))
        np.maximum.at(best,row[good],utility[good])
        use=good&(best[row]==utility)&(best[row]>0)
        sel=np.full(len(old),len(row),int)
        np.minimum.at(sel,row[use],np.flatnonzero(use))
        move=sel<len(row)
        new=old.copy();new[move]=q[sel[move]]
        yield name,new

def check(ds):
    b=source(ds)[0];m=solve(ds,plan(ds))
    s,x,old=base(ds,m)
    old=accept(s,old,starting_point(ds))[0]
    for k,q in find(s,old):
        h=hits(ds,q)-hits(ds,old)
        print(ds,k,'changes',sum(geo(q,old)>0),'net',h.sum(0),'fix/break',int(sum(h[:,2]>0)),int(sum(h[:,2]<0)),flush=True)
if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):check(ds)
