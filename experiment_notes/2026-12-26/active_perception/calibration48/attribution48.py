"""Post-hoc origin of residual errors relative to a paid answer. Never used to choose actions."""
from recourse48 import *
from check import geoinfo

def audit(ds):
    b=source(ds)[0];m=solve(ds,inputs48(ds))
    s,x,old=base(ds,m)
    final=accept(s,old,starting_point(ds))[0]
    h=hits(ds,final)
    g=geoinfo(ds)
    print(ds,'direct counts',np.bincount(s.r.s.ok[:,1:6].sum(1)), 'specific paid',b.spec[m>=2,7].mean().round(2))
    def report(key,pts,ok):
        gap=geo(pts,final);d=hits(ds,pts)-h
        close=(gap>25)&(gap<=750)&ok
        far=(gap>750)&ok
        print(key,'mid',close.sum(),(d[close,2]>0).sum(),(d[close,2]<0).sum(),'far',far.sum(),(d[far,2]>0).sum(),(d[far,2]<0).sum())
    for name,i in [('B',0),('G',6),('V',7),('med',b.a)]:
        report(name,s.r.x[b.i,i],s.r.s.ok[b.i,i])
    for j in [0,1]:
        q=s.r.city[:,j]
        valid=np.isfinite(q[:,0])&s.r.s.v
        report('alt'+str(j),q,valid)
        report('fallback'+str(j),q,valid&~s.r.s.spec[:,7])
    v=s.r.s.v
    print('V types',np.unique(g.kind[v],return_counts=True),flush=True)
if __name__=='__main__':
    for ds in sets:audit(ds)
