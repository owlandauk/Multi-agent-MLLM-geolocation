"""One random Qwen3 triple per image, shared between arms. Keep duplication by author."""
from correlated_eval import *
import json,sys


def author_split(c):
    b=cohort('complete',c)
    with np.load(ROOT/'yfcc26k_authors.npz') as z:
        m=np.isin(b.tie,z['tie'])
    assert m.sum()==16117 and not np.intersect1d(b.group[m],b.group[~m]).size
    for key in ('D','hit','a','tie','group','q','eligible','med','ref','city','prior','specific','street'):
        setattr(b,key,getattr(b,key)[m])
    b.idx=b.idx[:,m]
    b.vquota,b.xquota=[round(k*m.sum()/21423) for k in (19281,12796)]
    b.i=np.arange(m.sum())
    b.tieid=np.argsort(np.argsort(b.tie))
    b.limit=round(b.xquota*.45)
    return b


def stress(name,reps=2000,single=False):
    keys=('new','neutral','same_v','clean','consensus','old')
    rng=np.random.default_rng(6432182)
    arms=[ARMS[k] for k in keys]
    collect=[]
    for c in COMB:
        b=author_split(c) if name=='authors' else cohort(name,c)
        if collect:
            assert np.array_equal(b.group,group) and np.array_equal(b.tieid,tie)
        group,tie=b.group,b.tieid
        first,plans=planners(b)
        scores=np.stack([plans[a[1]] for a in arms],axis=-1)
        h=outcomes(b)-b.med
        collect.append((np.stack(first,axis=1),b.eligible,b.prior,scores,h.transpose(2,0,1,3)))
    q,eligible,prior,score,hit=[np.stack(col,axis=1) for col in zip(*collect)]
    _,g=np.unique(group,return_inverse=True)
    ng=int(g.max()+1)
    i=b.i
    n=len(i)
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
    if single:
        order=np.argsort(g,kind='stable')
        counts=np.bincount(g)
        start=counts.cumsum()-counts
        rng=np.random.default_rng(128462)
    for _ in range(reps):
        z=rng.integers(len(COMB),size=n)
        if single:
            m=np.zeros(n,int)
            m[order[start+rng.integers(counts)]]=1
            assert np.array_equal(np.bincount(g,weights=m),np.ones(ng))
        else:
            m=np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        scale=m.sum()/n
        pool=[]
        for j in (0,1):
            v=allocate(m,q[i,z,j],tie,round(int(b.vquota)*scale))
            el=np.r_[m-v,v]*eligible[i,z].T.ravel()
            quota=round(int(b.xquota)*scale)
            pool.append((v,allocate(el,prior[i,z].T.ravel(),tie2,min(int(el.sum()),quota))))
        budget=round(b.limit*scale)
        w=hit[i,z]
        rows=[]
        for j,(stage,k,terminal) in enumerate(arms):
            v,p=pool[stage]
            x=allocate(p,score[i,z,:,j].T.ravel(),tie2,budget)
            u=w[:,terminal]
            delta=(m-v-x[:n])@u[:,0]+x[:n]@u[:,1]+(v-x[n:])@u[:,2]+x[n:]@u[:,3]
            rows.append(delta)
        draws.append(np.array(rows)*100/m.sum())
    d=np.array(draws)
    result=dict(n=n,groups=ng,X=b.limit,win5=float((d[:,0].min(1)>0).mean()),
                previous=float((d[:,-1].min(1)>0).mean()),average=d[:,0].mean(0).tolist(),
                coarse_ci=np.percentile(d[:,0,4],[2.5,97.5]).tolist())
    for j,key in enumerate(keys[1:],1):
        diff=d[:,0]-d[:,j]
        macro=diff.mean(1)
        result[key]=dict(mean=float(macro.mean()),ci=np.percentile(macro,[2.5,97.5]).tolist(),win=float((macro>1e-10).mean()))
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    if single:result.update(X=budget,n=ng)
    result['reps']=reps
    (folder/('single.json' if single else 'stress.json')).write_text(json.dumps(result))
    print(name,result['win5'],result['previous'],result['neutral'],flush=True)

if __name__=='__main__':stress(sys.argv[1],1000,True) if '--single' in sys.argv else stress(sys.argv[1])
