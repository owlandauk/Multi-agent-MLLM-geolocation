"""Five-sample-only analysis of lexical and numerical specificity. No B,G,N,V on target."""
from specificity53 import *
from preserve49 import cap

def choose53(o):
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
    fmt=syntax(x);grid=fmt==0
    novel=fmt==4
    # Ignore rounded answers only when no nearby textual place backs the point.
    weak=grid&~(dist<=200)
    for name,p in [('counts',w),('rounded',np.where(weak,0,w)),('precision',w*(1+.5*novel)),
                    ('joint',np.where(weak,0,w*(1+.5*novel)))]:
        val=(kernel*p[:,None]).sum(2)
        for tag,keep in [('keep',span),('broad',wide>=wide[:,:1])]:
            i=np.where(keep&choices,val,-1.).argmax(1)
            yield name+tag,q[o.i,i]

def screen(ds):
    o=observe(ds);base=dict(cap(o))['counts']
    candidates=dict(choose53(o))
    np.testing.assert_allclose(candidates['countskeep'],base,equal_nan=True)
    ref=load(ds)[3];h=hits(ds,base)
    np.testing.assert_array_equal(hits(ds,o.med),ref['five'])
    print(ds,'-7B',(h-ref['five']).sum(0),'-8B',(h-ref['eight']).sum(0))
    for k,q in candidates.items():
        d=hits(ds,q)-h
        print(k,d.sum(0),flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
