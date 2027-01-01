"""Protect the coarse region in a five-response, single-output decoder."""
from region49 import *
def cap(o):
    x=o.pts
    loc=np.where(np.isfinite(o.loc),o.loc,o.geo)
    dist=geo(x,loc)
    y=np.where((dist<=200)[:,:,None],loc,x)
    q=np.concatenate([o.med[:,None],y],1)
    orig=geo(o.med[:,None],x)
    d=np.nan_to_num(geo(q[:,:,None],x[:,None]),nan=1.e7)
    a=np.nan_to_num(geo(q[:,:,None],y[:,None]),nan=1.e7)
    ok=np.isfinite(x[:,:,0]);choices=np.isfinite(q[:,:,0])
    w=np.where(np.isfinite(dist),.5+.5/(1+(dist/200)**2),.75)*ok
    kernel=sum(1/(1+(a/h)**4) for h in RADII[1:])
    val=(kernel*w[:,None]).sum(2)
    wide=(d<=2500).sum(2);mid=(d<=750).sum(2)
    safe=~((d>2500)&(orig[:,None]<=2500)).any(2)
    span=(wide>=wide[:,:1])&(mid>=mid[:,:1])
    broad=2*wide+mid
    cover=1/(1+(d/2500)**4)
    retain=(cover*ok[:,None]).sum(2)
    for name,eligible,ranking in [('keep',safe,val),('counts',span,val),('both',safe&span,val),
                                  ('outer',safe,val+wide),('smooth',safe,val+retain)]:
        k=np.where(eligible&choices,ranking,-1.).argmax(1)
        yield name,q[o.i,k]
def screen(ds):
    o=observe(ds);y=load(ds)[3]
    for k,q in cap(o):
        h=hits(ds,q)
        z=bootstrap(dict(plan=h,five=y['five'],eight=y['eight']),source(ds)[0].group,['five','eight'])
        print(ds,k,'-7B',(h-y['five']).sum(0),'-8B',(h-y['eight']).sum(0),'joint',round((z[:,0]>0).all(1).mean(),3),round((z>0).all((1,2)).mean(),3),flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
