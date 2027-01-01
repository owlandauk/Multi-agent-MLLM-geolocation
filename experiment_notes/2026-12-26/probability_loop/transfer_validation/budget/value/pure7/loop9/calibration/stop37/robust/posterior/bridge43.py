"""Construct a geodesic bridge between two weakly identified 200 km modes."""
from posterior43 import *

def endpoints(r):
    for tag,pts in [('raw',r.x),('lex',r.lex)]:
        near=geo(pts,r.p[:,None])
        mask=(near>200)&(near<=400)
        for key,j in [('direct',0),('a',r.anchor),('far',np.where(mask,near,-1).argmax(1)),('close',np.where(mask,near,1.e6).argmin(1))]:
            yield tag+'_'+key,pts[r.i,j],near[r.i,j]

def protect(r):
    d=geo(r.x,r.p[:,None])
    v=r.s.spec[:,7]&(d[:,7]<25)
    g=r.s.spec[:,6]&(d[:,6]<25)
    n=((d[:,9:]<25)&r.s.spec[:,9:]).any(1)
    near=(d[:,:6]<25).sum(1)
    reg=(d[:,:6]<200).sum(1)
    return dict(nov=~v,bare=~(g|v|n),weak=~(g|v|n)&(near<=1),low=~v&(near<=1),alone=near==0,
                uncertain=~v&(reg<=2),thin=reg<=1,none=~(v|g|n)&(near==0),isolated=~v&(reg<=1),
                outlier=~v&(reg<=1)&~g,discord=~v&(d[:,6]>200),nosnap=~v&~g)
def scan_bridge(ds):
    r=original(ds);old=hits(ds,r.p)
    rows={};guards=protect(r)
    for tag,q,gap in endpoints(r):
        for style in ['middle','edge','nudge']:
            frac={'middle':np.full(len(q),.5),'edge':np.minimum(.5,1-175/gap.clip(1)),'nudge':np.minimum(.5,24/gap.clip(1))}[style]
            pt=toward(r.p,q,frac)
            delta=hits(ds,pt)-old
            for key,gate in guards.items():
                mask=gate&(gap>200)&(gap<=400)
                rows[tag,style,key]=np.r_[mask.sum(),delta[mask].sum(0)]
    return rows

if __name__=='__main__':
    data=[scan_bridge(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,z in sorted(allz.items(),key=lambda x:x[1][:3,3].sum(),reverse=True):
        if z[:3,1:].sum(1).min()>=-2 and z[:3,3].min()>0:print(k,'m',z[:,0],'net',z[:,1:].sum(1),'200',z[:,3],'dis',z[3,1:])
