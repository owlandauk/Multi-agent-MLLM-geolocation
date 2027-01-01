"""Paired bootstrap with repeated acquisition, same V quota and verifier shortlist."""
from obs_screen import *
from obs_channel import sensor
import json
def plans(b):
    def rank(s):
        return np.lexsort((np.tile(b.tie,2),-s.T.ravel()))
    return {k:rank(getattr(b,k)) for k in ('prior','sensor','flat','rule','mass')}
def compare(ds,suffix,reps=4000,seed=30001228):
    with np.load('/private/tmp/geo_pomdp_budget/'+ds+suffix+'.npz') as u:
        b=SimpleNamespace(**u)
    n=len(b.tie)
    b.i=np.arange(n)
    _,g=np.unique(b.group,return_inverse=True)
    ng=int(g.max()+1)
    rng=np.random.default_rng(seed)
    vorder=np.lexsort((b.tie,-b.q))
    orders=plans(b)
    def top(m,order,target):
        counts=m[order]
        out=np.empty_like(counts)
        out[order]=np.minimum(counts,np.maximum(0,target-counts.cumsum()+counts))
        return out
    vv,xx=int(b.vquota),int(b.xquota)
    tags=['rule','sensor','flat','mass']
    rates=[.4,.45,.5]
    quotas=np.rint(np.array(rates)*xx).astype(int)
    # When each allocated X changes no radius, its contribution is zero.
    stop=[b.h[2*j]-b.ref for j in (0,1)]
    gain=np.concatenate([b.h[2*j+1]-b.ref-stop[j] for j in (0,1)])
    nz=np.flatnonzero(gain.any(1))
    mat=gain[nz].astype(int)
    sparse=[(sel,d[sel].astype(int)) for d in stop for sel in [np.flatnonzero(d.any(1))]]
    ranks={k:np.argsort(o)[nz] for k,o in orders.items()}
    out={}; caps=0
    draws=np.empty((reps,len(tags),len(rates),5))
    offsets=np.empty((reps,2,5))
    contrasts=np.column_stack([b.ref-b.direct,b.ref-b.med]).astype(int)
    for it in range(reps+1):
        m=np.ones(n,int) if not it else np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        count=int(m.sum())
        if it:offsets[it-1]=100*(m@contrasts).reshape(2,5)/count
        v=top(m,vorder,round(vv*count/n))
        el=np.r_[(m-v)*b.eligible[:,0],v*b.eligible[:,1]]
        pool=top(el,orders['prior'],round(xx*count/n))
        budgets=np.rint(quotas*count/n).astype(int)
        caps+=int(pool.sum()<budgets[-1])
        base=sum(w[i]@M for w,(i,M) in zip((m-v,v),sparse))
        for t,tag in enumerate(tags):
            o=orders[tag]
            cnt=pool[nz]
            prev=pool[o].cumsum()[ranks[tag]]-cnt
            diff=base+np.minimum(cnt,np.maximum(0,budgets[:,None]-prev))@mat
            if it:
                draws[it-1,t]=100*diff/count
                continue
            assert v.sum()==vv
            for k,quota in enumerate(quotas):
                use=top(pool,o,quota)
                x=use[:n]+use[n:]
                assert x.sum()==quota and np.all(x<=pool[:n]+pool[n:])
                h=b.h[v*2+x,b.i]
                assert np.array_equal(diff[k],(h-b.ref).sum(0))
                row=out.setdefault(str(rates[k]),{})[tag]=dict(calls=int(quota),n=n,initial=xx,net=diff[k].tolist(),acc=(100*h.mean(0)).tolist())
                for name,other in [('bare7',b.labels[:,0]),('bare32',b.labels[:,3]),('v3',b.ref),('direct',b.direct),('med',b.med)]:
                    row[name]=(100*(h-other).mean(0)).tolist()
                row['names']=int(b.name_count)
    for t,tag in enumerate(tags):
        for k,r in enumerate(rates):
            row=out[str(r)][tag]
            net=draws[:,t,k]
            row.update(reps=reps,seed=seed,groups=int(ng),caps=caps,win5=float((net.min(axis=1)>0).mean()))
            for z,label in enumerate(('direct','med')):
                paired=net+offsets[:,z]
                row[label+'_win5']=float((paired.min(1)>1.e-10).mean())
                row[label+'_ci']=np.percentile(paired,[2.5,97.5],axis=0).tolist()
            for j,name in enumerate(tags[:3]):
                diff=net-draws[:,j,k]
                row['vs_'+name]=dict(ci=np.percentile(np.stack([diff.mean(1),diff[:,2]],1),[2.5,97.5],axis=0).tolist(),
                    macro_win=float((diff.mean(1)>1.e-10).mean()))
    for r,rows in out.items():print(ds,r,[(k,round(v['win5'],4),sum(v['net']),v['net'][2]) for k,v in rows.items()],flush=True)
    return out
if __name__=='__main__':
    import sys
    for suffix in sys.argv[1:]:
        result={}
        for ds in [DS[1],DS[0],DS[2]]:
            result[ds]=compare(ds,suffix)
            Path(__file__).with_name('obs'+suffix+'.json').write_text(json.dumps(result,indent=1))
