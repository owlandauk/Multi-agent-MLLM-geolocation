"""Geometry and archive-only evidence on exactly the five acquired samples."""
from five49 import *
def decode(o):
    x=o.pts
    loc=np.where(np.isfinite(o.loc),o.loc,o.geo)
    dist=geo(x,loc)
    y=np.where((dist<=200)[:,:,None],loc,x)
    q=np.concatenate([o.med[:,None],y],1)
    orig=geo(o.med[:,None],x)
    d=np.nan_to_num(geo(q[:,:,None],x[:,None]),nan=1.e7)
    after=np.nan_to_num(geo(q[:,:,None],y[:,None]),nan=1.e7)
    ok=np.isfinite(x[:,:,0])
    choices=np.isfinite(q[:,:,0])
    safe=~np.logical_or.reduce([((d>r)&(orig[:,None]<=r)).any(2) for r in RADII[2:]])
    local=sum(1/(1+(after/h)**2) for h in RADII[1:]).sum(2)
    basic=q[o.i,np.where(safe,local,-1.).argmax(1)]
    yield 'lex',basic
    # Cap outlier losses by geographic scale, impose a confidence penalty on
    # radius-violating cross-border guesses, and correct for missing replies.
    wide=(after<=2500).sum(2);reg=(after<=750).sum(2);mid=(after<=200).sum(2)
    exact=(after<=25).sum(2)
    weight=1/(1+(dist/200)**2)
    w=np.where(np.isfinite(weight),.5+.5*weight,.75)*ok
    kernel=sum(1/(1+(after/h)**4) for h in RADII[1:])
    for name,val in [('broad',2*wide+reg+mid+.25*exact),
                     ('regional',local),('coherent',(kernel*w[:,None]).sum(2))]:
        j=np.where(choices,val,-1).argmax(1)
        p=q[o.i,j]
        yield name,np.where((geo(p,basic)>200)[:,None],p,basic)
def assess(ds):
    o=observe(ds);y=load(ds)[3]
    for k,q in decode(o):
        h=hits(ds,q)
        print(ds,k,'-7B',(h-y['five']).sum(0),'-8B',(h-y['eight']).sum(0),flush=True)
if __name__=='__main__':
    for ds in sets:assess(ds)
