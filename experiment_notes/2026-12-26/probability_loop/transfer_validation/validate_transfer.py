"""Paired, re-allocated bootstrap with common actions for every terminal decision."""
from evaluate_transfer import *
def bootstrap_many(ds,b,r,variants,reps,seed):
    _,g=np.unique(b['group'],return_inverse=True)
    ng=int(g.max()+1)
    n=len(g)
    q,x0,x1,expected=r
    vorder=np.lexsort((b['tie'],-q))
    xorder=np.lexsort((np.tile(b['tie'],2),-np.r_[x0,x1]))
    def top(m,order,target):
        counts=m[order]
        out=np.empty_like(counts)
        out[order]=np.minimum(counts,np.maximum(0,target-counts.cumsum()+counts))
        return out
    dv,dx=QUOTAS[ds]
    rng=np.random.default_rng(seed)
    nets=[]
    sparse=[]
    for j in range(4):
        mat=np.concatenate([(s['hit'][:,j].astype(int)-b['ref']) for s in variants.values()],axis=1)
        idx=np.flatnonzero(mat.any(1))
        sparse.append((idx,mat[idx]))
    cap=0
    for i in range(reps+1):
        m=np.ones(n,dtype=int) if not i else np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        count=int(m.sum())
        v=top(m,vorder,round(dv*count/n))
        el=np.r_[(m-v)*b['eligible'][:,0],v*b['eligible'][:,1]]
        target=round(dx*count/n)
        cap+=int(el.sum()<target)
        use=top(el,xorder,min(target,el.sum()))
        a,z=use[:n],use[n:]
        gains=sum(w[idx]@M for w,(idx,M) in zip((m-v-a,a,v-z,z),sparse)).reshape(-1,5)
        if i==0:
            assert np.array_equal(v,expected[0]) and np.array_equal(a+z,expected[1])
            for k,bank in enumerate(variants.values()):
                assert np.array_equal(gains[k],(hits(bank,*expected)-b['ref']).sum(0))
        else:nets.append(100*gains/count)
    nets=np.array(nets)
    out={}
    for i,(tag,variant) in enumerate(variants.items()):
        h=hits(variant,*expected)
        ref=hits(variants['frozen'],*expected)
        a=nets[:,i];diff=(a-nets[:,0]).mean(1)
        out[tag]=dict(win5=float((a.min(1)>0).mean()),win=(a>0).mean(0).tolist(),ci_vs_frozen=np.percentile(diff,[2.5,97.5]).tolist(),
              ci_vs_v3=np.percentile(a.mean(1),[2.5,97.5]).tolist(),gain=(h>ref).sum(0).tolist(),lost_vs_frozen=(h<ref).sum(0).tolist(),
              accuracy=(100*h.mean(0)).tolist(),**summary(ds,variant,expected))
    return dict(reps=reps,seed=seed,groups=ng,images=n,cap=cap,stats=out)

def evaluate(ds,small):
    key,b,t,r,f=split(ds,small)
    variants=banks(ds,b,t,f)
    out=bootstrap_many(key,b,r,variants,4000,30001228)
    if small:
        check=bootstrap_many(key,b,r,{'frozen':t,'all':variants['all']},2000,9210017)
        assert check['stats']['frozen']['win5']==.641
        out['matched']=check
    summary_table={}
    for dv,dx in product((.98,1.,1.02),repeat=2):
        nv,nx=QUOTAS[key]
        q,x0,x1,_=r
        v=take(q,np.ones(len(q),bool),b['tie'],round(nv*dv))
        el=np.where(v,b['eligible'][:,1],b['eligible'][:,0])
        x=take(np.where(v,x1,x0),el,b['tie'],round(nx*dx))
        summary_table[f'{dv}_{dx}']={k:(hits(variants[k],v,x)-b['ref']).sum(0).tolist() for k in ('frozen','all','relative_full')}
    out['budgets']=summary_table
    print(key,{k:out['stats'][k]['win5'] for k in ('frozen','all','both','relative_full')},flush=True)
    return key,out
if __name__=='__main__':
    verify()
    out={}
    for ds,small in reversed(SPLITS):
        key,outcome=evaluate(ds,small)
        out[key]=outcome
        (DIR/'transfer.json').write_text(json.dumps(out,indent=1))
