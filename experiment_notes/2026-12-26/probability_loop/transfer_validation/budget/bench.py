import numpy as np
from types import SimpleNamespace
from pathlib import Path
DS=['im2gps3k','yfcc4k','yfcc26k','yfcc26k_authors']
C=[0,4,5,6,7,8]
def read(ds):
    with np.load('/private/tmp/geo_pomdp_budget/'+ds+'.npz') as u:
        b=SimpleNamespace(**u)
    b.i=np.arange(len(b.a))
    b.orig=b.labels[b.i,b.idx[b.i,b.v*2+b.x]]
    b.el=b.eligible[b.i,b.v.astype(int)]
    b.no=b.idx[b.i,b.v*2]
    b.yes=b.idx[b.i,b.v*2+1]
    return b
def select(b,k,p):
    x=np.zeros(len(b.a),bool)
    z=np.lexsort((b.tie,-np.where(b.el,k,-np.inf)))[:round(b.x.sum()*p)]
    x[z]=True
    return x
def summary(b,h):
    z=(h-b.ref).sum(0)
    return z,round(100*(h-b.orig).mean(),3)
def diag(b):
    i,D,a,v,h=b.i,b.D,b.a,b.v,b.labels
    Y=lambda j:h[i,j]
    A=Y(a)
    k=b.no
    na=(D[i,a][:,C]<=200).sum(1)
    print('full',summary(b,b.orig),'bare', (b.orig-h[:,0]).sum(0),'no32',summary(b,Y(k)))
    for label,mask in [('all',i>=0),('elig',b.el),('conf',b.con),('noV',b.el&~v),('city',b.el&b.city),('no_city',b.el&~b.city),('near',b.el&(D[i,a,1]<=500)),('far',b.el&(D[i,a,1]>500)),*[(str(j),b.el&(na==j)) for j in range(1,7)]]:
        gap=(Y(b.yes)-Y(k))[mask]
        print(label,mask.sum(),gap.sum(0), '200 vs stop',[(Y(j)-Y(k))[mask,2].sum().item() for j in (0,1,2,3,a)],'X',b.x[mask].sum())
if __name__=='__main__':
    for ds in DS[:3]:
        print(ds);diag(read(ds))
