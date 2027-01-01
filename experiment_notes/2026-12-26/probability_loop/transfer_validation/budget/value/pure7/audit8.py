"""Sensitivity to the geographic prior with out-of-photographer histogram estimates."""
from lock8 import *
import decision8

def external(s,fold,r=750,sl=True):
    D=s.D;c=s.cc;valid=s.ok[:,:6]&(c[:,:6]>0)
    mask=(D[:,:6,:6]<=r).sum(2)>=4
    def count(f):
        h=np.zeros((5,int(c.max())+1))
        np.add.at(h,(fold[:,None],c[:,:6]),valid*f)
        return h.sum(0)-h
    total=count(valid)
    yes=count(mask)
    rate=yes.sum(1)/total.sum(1)
    g=(yes-total*rate[:,None])/(total+(30 if sl else 1.e-6))
    return g[fold[:,None],c]
def test(ds):
    b=cohort7(ds)
    _,g=np.unique(b.group,return_inverse=True)
    s=visible(b)
    baseline=b.hit[b.i,choose(s)]
    base=decision8.correction
    runs=[]
    try:
        for seed in range(10):
            fold=np.random.default_rng(seed).permutation(g.max()+1)[g]%5
            decision8.correction=lambda s,r,sl:external(s,fold,r,sl)
            k=decide(s)
            runs.append((b.hit[b.i,k]-baseline).sum(0))
    finally:decision8.correction=base
    print(ds,'net gains vs frozen B, min/med/max',np.percentile(runs,[0,50,100],axis=0).astype(int))
if __name__=='__main__':
    for name in ALL:test(name)
