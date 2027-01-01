"""One randomly chosen triple per original image, shared by every comparator."""
from rel_boot import *
from pivot_boot import top
import sys
def stress(ds,reps=2000):
    seed=6432182
    rng=np.random.default_rng(seed)
    methods=('gain_inactive','neutral','agreement','moves','pivot','consensus')
    arrays=[]
    for c in COMB:
        b=load(ds,c) if ds!=DS[3] else subset(c)
        scores_by_key=matched(b)
        x=np.stack([scores_by_key[k] for k in methods],axis=-1)
        w=b.hit[b.i,revised(b)]-b.med
        if arrays:
            assert np.array_equal(group,b.group) and np.array_equal(b.tieid,tie)
        group=b.group
        tie=b.tieid
        arrays.append((b.q,b.eligible,b.prior,x,w.transpose(1,0,2)))
    q,eligible,prior,score,h=[np.stack(col,axis=1) for col in zip(*arrays)]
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
    for _ in range(reps):
        z=rng.integers(len(COMB),size=n)
        m=np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        scale=m.sum()/n
        v=allocate(m,q[i,z],tie,round(int(b.vquota)*scale))
        el=np.r_[m-v,v]*eligible[i,z].T.ravel()
        quota=round(int(b.xquota)*scale)
        pool=allocate(el,prior[i,z].T.ravel(),tie2,min(int(el.sum()),quota))
        budget=round(b.limit*scale)
        w=h[i,z]
        stop=(m-v)@w[:,0]+v@w[:,2]
        gain=np.vstack([w[:,1]-w[:,0],w[:,3]-w[:,2]])
        rank=score[i,z].transpose(2,1,0).reshape(len(methods),-1)
        obs=[stop+allocate(pool,r,tie2,budget)@gain for r in rank]
        draws.append(np.array(obs)*100/m.sum())
    draws=np.array(draws)
    result=dict(seed=seed,reps=reps,n=n,win5=float((draws[:,0].min(1)>0).mean()),coarse_ci=np.percentile(draws[:,0,4],[2.5,97.5]).tolist())
    for j,k in enumerate(methods[1:],1):
        diff=draws[:,0]-draws[:,j]
        macro=diff.mean(1)
        result[k]=dict(coarse=float(diff[:,4].mean()),mean=float(macro.mean()),ci=np.percentile(macro,[2.5,97.5]).tolist(),win=float((macro>1e-10).mean()))
    print(ds,result['win5'],result['neutral'],flush=True)
    return result
if __name__=='__main__':
    for ds in sys.argv[1:]:
        Path(__file__).with_name('rel_random_'+ds+'.json').write_text(json.dumps(stress(ds),indent=1))

