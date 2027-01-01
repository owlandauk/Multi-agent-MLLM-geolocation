"""Paired cluster resampling with reallocation at common call counts."""
from stages import *
from robust import verify_scalar

PAIRS={'previous':('previous','previous'),'selected':('selected','selected'),
       'hybrid':('fixed','novel'),'hybrid_plain':('fixed','fixed')}

def check(ds,b,reader):
    out={}
    for name,pair in PAIRS.items():
        r=staged(b,QUOTAS[ds],*pair)
        v,x,el=r
        limited={k:b[k].copy() for k in ('dist','geo','city','anchor_col','tie','av','vg',
                                        'v_street','v_city','v_score','eligible')}
        for k in ('av','vg','v_score'):limited[k][~v]=np.nan
        for k in ('v_street','v_city'):limited[k][~v]^=True
        limited['eligible'][np.arange(len(v)),(~v).astype(int)]^=True
        rt=staged(limited,QUOTAS[ds],*pair)
        assert all(np.array_equal(a,z) for a,z in zip(r,rt))
        if name in ('selected','hybrid'):
            verify_scalar(b,ds,reader,r)
        out[name]=hits(b,v,x)
    result={}
    for name,h in out.items():
        stats={k:paired(h-other,b['group']) for k,other in dict(V3=b['ref'],**out).items() if k!=name}
        stats['subsets']={k[5:]:paired((h-b['ref'])[z],b['group'][z]) for k,z in b.items() if k.startswith('mask_')}
        result[name]=stats
    return result

def reallocate(ds,b,reps=1000,custom=None):
    inv=inventory(b) if custom is None else custom
    pairs=PAIRS if custom is None else {k:k for k in inv}
    ng,groups=np.unique(b['group'],return_inverse=True)
    n=len(groups)
    order={}
    for name,pair in pairs.items():
        v,x0,x1=inv[pair][:3]
        order[name]=(np.lexsort((b['tie'],-v)),np.lexsort((np.tile(b['tie'],2),-np.r_[x0,x1])))
    def top(m,priority,target):
        counts=m[priority]
        chosen=np.minimum(counts,np.maximum(0,target-counts.cumsum()+counts))
        out=np.empty_like(chosen)
        out[priority]=chosen
        return out
    dv,dx=QUOTAS[ds]
    rng=np.random.default_rng(20261228)
    delta=b['hit'].astype(int)-b['ref'][:,None,:]
    stats={name:[] for name in order}
    capped=0
    for j in range(reps+1):
        m=np.ones(n,dtype=int) if not j else np.bincount(rng.integers(len(ng),size=len(ng)),minlength=len(ng))[groups]
        count=int(m.sum())
        nv,nx=round(dv*count/n),round(dx*count/n)
        vs={k:top(m,o[0],nv) for k,o in order.items()}
        elig={k:np.r_[(m-v)*b['eligible'][:,0],v*b['eligible'][:,1]] for k,v in vs.items()}
        cap=min(nx,min(z.sum() for z in elig.values()))
        capped+=int(cap<nx)
        for k,v in vs.items():
            x=top(elig[k],order[k][1],cap)
            assert v.sum()==nv and x.sum()==cap
            off,on=x[:n],x[n:]
            if not j:
                r=staged(b,QUOTAS[ds],*PAIRS[k]) if custom is None else inv[k][3]
                assert np.array_equal(v,r[0]) and np.array_equal(off+on,r[1])
                continue
            net=sum(w@delta[:,i,:] for i,w in enumerate((m-v-off,off,v-on,on)))
            stats[k].append(100*net/count)
    def describe_draws(a):
        return dict(all5=float((a.min(1)>0).mean()),win_rate=(a>0).mean(0).tolist(),
                    macro95=np.percentile(a.mean(1),[2.5,97.5]).tolist(),
                    pp95=np.percentile(a,[2.5,97.5],axis=0).tolist())
    out=dict(reps=reps,common_cap_draws=capped)
    for k,z in stats.items():
        out[k]=describe_draws(np.array(z))
        for ref in ('previous','hybrid_plain'):
            if k!=ref and ref in stats:out[k]['vs_'+ref]=describe_draws(np.array(z)-stats[ref])
    return out

if __name__=='__main__':
    reader=Reader()
    results={}
    for ds in [DEV]+TEST:
        b=data(ds)
        fixed=check(ds,b,reader)
        print(ds,'scalar passed',flush=True)
        dynamic=reallocate(ds,b)
        results[ds]=dict(fixed=fixed,dynamic=dynamic)
        put('validation.json',results)
        print(ds,dynamic['common_cap_draws'],[(k,dynamic[k]['all5']) for k in PAIRS],flush=True)
