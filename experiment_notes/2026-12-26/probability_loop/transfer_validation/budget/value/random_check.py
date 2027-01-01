"""Matched random-triple sensitivity test with the same seed as the frozen run."""
from dv_validate import *
def stress(name,reps=2000):
    collect=[]
    for c in COMB:
        b=setup(name,c)
        if collect:assert np.array_equal(group,b.group) and np.array_equal(tie,b.tieid)
        group,tie=b.group,b.tieid
        ranks,_=plan(b)
        collect.append((b.vscore,b.eligible,b.prior,ranks[:,:,:3],(b.out-b.med).transpose(1,0,2)))
    q,eligible,prior,score,hit=[np.stack(col,axis=1) for col in zip(*collect)]
    _,g=np.unique(group,return_inverse=True)
    ng=int(g.max()+1)
    i=b.i;n=len(i)
    tie2=np.tile(tie,2)
    def allocate(m,k,t,budget):
        ids=np.flatnonzero(m)
        order=ids[np.lexsort((t[ids],-k[ids]))]
        count=m[order]
        out=np.zeros_like(m)
        out[order]=np.minimum(count,np.maximum(0,budget-count.cumsum()+count))
        assert out.sum()==budget
        return out
    draws=[]
    rng=np.random.default_rng(6432182)
    for _ in range(reps):
        z=rng.integers(len(COMB),size=n)
        m=np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        scale=m.sum()/n
        v=allocate(m,q[i,z],tie,round(int(b.vquota)*scale))
        el=np.r_[m-v,v]*eligible[i,z].T.ravel()
        quota=round(int(b.xquota)*scale)
        pool=allocate(el,prior[i,z].T.ravel(),tie2,min(int(el.sum()),quota))
        budget=round(b.limit*scale)
        h=hit[i,z]
        base=(m-v)@h[:,0]+v@h[:,2]
        delta=np.vstack([h[:,1]-h[:,0],h[:,3]-h[:,2]])
        ranks=score[i,z].transpose(2,1,0).reshape(3,-1)
        draws.append(np.array([base+allocate(pool,r,tie2,budget)@delta for r in ranks])*100/m.sum())
    d=np.array(draws)
    win=(d.min(2)>0).mean(0)
    assert np.isclose(win[1],json.loads((ref.OUT/name/'stress.json').read_text())['win5'])
    np.save(CACHE/name/'random.npy',d)
    print(name,win,'vs frozen/neutral',np.round((d[:,0:1]-d[:,1:]).mean((0,2)),4),flush=True)
if __name__=='__main__':stress(sys.argv[1])
