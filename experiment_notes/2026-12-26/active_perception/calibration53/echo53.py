"""Audit whether the second reply can corroborate an independent geographic mode."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'calibration52'))
from validate52 import *
from candidate_stop37 import after_v
from posterior43 import freq

def raw(b,ix,a):
    sl=slice(9,14) if a==1 else slice(7,8)
    return b.P[ix,sl],b.spec[ix,sl],b.D[ix,sl,:7]

def state53(b,ix,a,ref,r=200.):
    pts,sp,d=raw(b,ix,a)
    valid=sp&np.isfinite(pts).all(-1)
    # Agreement by a nonidentical coordinate can be more informative than a copied answer.
    far=geo(pts,ref[ix,None])>r
    agree=(d[:,:,:6]<=r).any(-1)
    g=d[:,:,6]<=r
    dup=(d<=1).any(-1)
    anchor=valid&far&agree
    return np.select([(anchor&~dup).any(1),anchor.any(1),(valid&far&g).any(1),
                      (valid&far).any(1),valid.any(1)],np.arange(5),5)

def witness53(b,ix,ref,scale=200.):
    n,ns,_=raw(b,ix,1);v,vs,_=raw(b,ix,2)
    d=geo(n,v)
    shared=(d<=scale)&ns&vs
    alt=geo(n,ref[ix,None])>scale
    return np.select([(shared&alt&(d>1)).any(1),(shared&alt).any(1),shared.any(1)],
                [0,1,2],3)

def audit(ds):
    b=source(ds)[0];r=allocate(ds,inputs48(ds,1200))['plan']
    ref=starting_point(ds)
    t=table50(ds)[0]
    for a in [1,2]:
        ii=b.i[(r&a)>0]
        u=t[3,ii]-t[a,ii]
        z=state53(b,ii,a,ref)
        c=witness53(b,ii,ref)
        print(ds,'first',a,'scope,200+,200-,sum')
        for desc,f in [('seen',z),('oracle_pair',c)]:
            print(desc,[(int((f==j).sum()),int((u[f==j,2]>0).sum()),int((u[f==j,2]<0).sum()),int(u[f==j].sum())) for j in np.unique(f)],flush=True)
if __name__=='__main__':
    for ds in sets:audit(ds)
