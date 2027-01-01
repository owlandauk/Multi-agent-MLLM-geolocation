"""Paired photographer bootstrap. Recompute both quotas within every draw."""
from budget_compare import *
import json
def compare(ds,reps=4000,seed=30001228):
    b=read(ds)
    n=len(b.v)
    _,g=np.unique(b.group,return_inverse=True)
    ng=int(g.max()+1)
    rng=np.random.default_rng(seed)
    vorder=np.lexsort((b.tie,-b.q))
    def top(m,order,target):
        counts=m[order]
        out=np.empty_like(counts)
        out[order]=np.minimum(counts,np.maximum(0,target-counts.cumsum()+counts))
        return out
    configs={'previous':('old','old',1.),'limited':('old','support',.6),
             'mixed':('mixed','support',.6),'nested':('mixed','support',.6),'simple':('rule','support',.6),'routing':('mixed','old',.6),'balance':('mixed','support',.75)}
    plans={}
    for tag,(mode,kind,p) in configs.items():
        s,idx=build(b,mode,kind)
        order=np.lexsort((np.tile(b.tie,2),-s.T.ravel()))
        bank=[]
        for j in range(4):
            mat=b.labels[b.i,idx[:,j]]-b.ref
            sel=np.flatnonzero(mat.any(1))
            bank.append((sel,mat[sel].astype(int)))
        plans[tag]=(order,bank,idx,round(b.x.sum()*p))
    out={tag:{} for tag in plans}
    results={tag:[] for tag in plans}
    caps=dict.fromkeys(plans,0)
    for it in range(reps+1):
        m=np.ones(n,int) if not it else np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        count=int(m.sum())
        v=top(m,vorder,round(b.v.sum()*count/n))
        el=np.r_[(m-v)*b.eligible[:,0],v*b.eligible[:,1]]
        for tag,(order,bank,idx,quota) in plans.items():
            target=round(quota*count/n)
            x=top(shortlist if tag in ("nested","simple","routing","balance") else el,order,target)
            if tag=="previous":shortlist=x
            a,z=x[:n],x[n:]
            caps[tag]+=int(x.sum()!=target)
            d=sum(w[i]@M for w,(i,M) in zip((m-v-a,a,v-z,z),bank))
            if it:
                results[tag].append(100*d/count)
                continue
            assert np.array_equal(v,b.v) and x.sum()==quota
            h=b.labels[b.i,idx[b.i,v*2+a+z]]
            assert np.array_equal(d,(h-b.ref).sum(0))
            if tag=='previous':
                assert np.array_equal(a+z,b.x) and np.array_equal(h,b.orig)
            out[tag]=dict(n=n,calls=quota,groups=ng,hits=d.tolist(),accuracy=(100*h.mean(0)).tolist())
            for key,ref in [('bare7',b.labels[:,0]),('bare32',b.labels[:,3]),('v3',b.ref),('prev',b.orig)]:
                delta=h-ref
                out[tag][key]=dict(pp=(100*delta.mean(0)).tolist(),mean=100*delta.mean(),net=delta.sum(0).tolist())
    for tag,totals in results.items():
        net=np.array(totals)
        out[tag].update(win5=float((net.min(axis=1)>0).mean()),win=(net>0).mean(0).tolist(),caps=caps[tag])
        for key in ('previous','limited','v3','simple','routing'):
            diff=net-(0. if key=='v3' else np.array(results[key]))
            out[tag][key+'_ci']=np.percentile(np.stack([diff.mean(1),diff[:,2]],1),[2.5,97.5],axis=0).tolist()
    print(ds,[(k,round(v['win5'],4),v['hits']) for k,v in out.items()],flush=True)
    return out
if __name__=='__main__':
    result={}
    for ds in DS:
        result[ds]=compare(ds)
        Path(__file__).with_name('nested.json').write_text(json.dumps(result,indent=1))
