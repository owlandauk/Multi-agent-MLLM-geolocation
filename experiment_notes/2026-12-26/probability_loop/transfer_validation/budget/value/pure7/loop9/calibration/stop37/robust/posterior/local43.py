"""Generate nearby alternatives from a soft spatial posterior, retain broad support."""
from posterior43 import *
def neighborhood(r,c):
    prior=c.pool[:,0]
    for typ,pts in [('raw',r.x),('resolved',c.pts),('lex',r.lex)]:
        near=geo(pts,prior[:,None])
        mask=(near>1)&(near<=400)
        for tag,i in [('direct',0),('g',6),('a',r.anchor),('v',7)]:
            j=pts[r.i,i]
            yield (typ,tag),j,near[r.i,i]
        for kind,nodes in [('closest',np.where(mask,near,1.e6).argmin(1)),('farthest',np.where(mask,near,0.).argmax(1))]:
            yield (typ,kind),pts[r.i,nodes],np.where(mask.any(1),near[r.i,nodes],0.)
    for score,pw in [(posterior(c,k,.5),k) for k in [0.,.5]]:
        for radius in [200,400,750]:
            choices=(c.gap>1)&(c.gap<=radius)
            j=np.where(choices,score,-1e6).argmax(1)
            yield ('post',pw,radius),c.pool[r.i,j],c.gap[r.i,j]

def scan_near(ds):
    r=original(ds);c=cloud43(ds,r)
    base=hits(ds,r.p)
    rows={}
    for key,q,gap in neighborhood(r,c):
        for fraction in [1.,.5]:
            new=toward(r.p,q,np.full(len(q),fraction))
            delta=hits(ds,new)-base
            for lo,hi in [(1,25),(25,200),(200,400),(400,750)]:
                mask=(gap>lo)&(gap<=hi)
                rows[key,fraction,lo]=np.r_[mask.sum(),delta[mask].sum(0)]
    return rows

if __name__=='__main__':
    data=[scan_near(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,z in allz.items():
        if z[3,3]>=3 or (z[:,1:].sum(1).min()>=-2 and z[:,1:].sum()>=6):print(k,'m',z[:,0],'net',z[:,1:].sum(1),'200',z[:,3],'dis',z[3,1:])
