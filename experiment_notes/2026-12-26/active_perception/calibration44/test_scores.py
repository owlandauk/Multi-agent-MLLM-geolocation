from score import *
from final43 import hits
def metrics(prob,truth):
    # Fixed bins. Zero padding on empty bins contributes zero ECE.
    idx=np.minimum(9,(prob*10).astype(int))
    err=prob-truth
    ece=sum(abs((err*(idx==i)).sum(0)) for i in range(10))/len(err)
    return ((err**2).mean(0),ece)
def test(ds):
    m,p=freeze(ds);s=state(ds,m)
    np.testing.assert_allclose(s.old,p,atol=1.e-8)
    bases=opinions(s)
    variants=dict(full=fuse(bases),noSL=fuse(bases,False),noDST=fuse(bases,True,False),naive=fuse(opinions(s,False)))
    truth=hits(ds,p)
    print(ds,'Brier ECE',[(k,np.round(np.mean(metrics(y.prob[:,0],truth),1),4)) for k,y in variants.items()],flush=True)
    rows={}
    for variant,y in variants.items():
        assert (y.prob>=-1.e-9).all() and (y.prob<=1+1.e-9).all()
        for name,j,margin in choose(s,y):
            delta=hits(ds,s.q[s.r.i,j])-truth
            for cut in (0.,.025,.075,.15):
                gate=margin>cut
                rows[variant,name,cut]=np.r_[gate.sum(),delta[gate].sum(0)]
    return rows
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    rows=[test(ds) for ds in sets]
    for k in rows[0]:
        if k[0]=='full' and k[2] in (.025,.075):
            z=np.stack([a[k] for a in rows])
            print(k[1:],z[:,0],z[:,1:].sum(1),z[:,3],z[3,1:])
