"""Paired photographer replay with a new seed, matched per-draw call caps and net fixes."""
from paired_policy import *

from sequential_gain import CANDIDATE as MAIN
PREV=Sequential(protect='off',adjustment=0.)
CASES=dict(previous=PREV,main=MAIN,posterior=replace(MAIN,protect='posterior'),
           no_SL=replace(MAIN,sl=False),no_DST=replace(MAIN,dst=False),
           no_guard=replace(MAIN,protect='off'),
           reactive=replace(MAIN,lookahead=False,feedback=False),
           no_plan=replace(MAIN,lookahead=False,feedback=False,protect='off'),
           fixed_SL=replace(MAIN,regularization=1.),no_names=replace(MAIN,adjustment=0.))

def scores(ds,b,nm):
    return {k:info(ds,b,nm,c) for k,c in CASES.items()}

def resample(ds,b,plans,reps=2000,*,seed=20261230,banks=None):
    names,cluster=np.unique(b['group'],return_inverse=True)
    n=len(cluster)
    priority={}
    for k,(v,x0,x1,_) in plans.items():
        priority[k]=np.lexsort((b['tie'],-v)),np.lexsort((np.tile(b['tie'],2),-np.r_[x0,x1]))
    def top(m,order,target):
        counts=m[order]
        out=np.empty_like(counts)
        out[order]=np.minimum(counts,np.maximum(0,target-counts.cumsum()+counts))
        return out
    dv,dx=QUOTAS[ds]
    rng=np.random.default_rng(seed)
    # Aggregate only the sparse changed rows for each action pair.
    if banks is None:banks={}
    sparse={}
    for k in plans:
        bank=banks.get(k,b)
        assert np.array_equal(bank['ids'],b['ids'])
        diff=bank['hit'].astype(int)-b['ref'][:,None,:]
        rows=[np.flatnonzero(z.any(1)) for z in diff.transpose(1,0,2)]
        sparse[k]=(rows,[diff[z,j] for j,z in enumerate(rows)])
    effects={k:[] for k in plans}
    caps=0
    for j in range(reps+1):
        m=np.ones(n,dtype=int) if not j else np.bincount(rng.integers(len(names),size=len(names)),minlength=len(names))[cluster]
        count=int(m.sum())
        nv,nx=round(dv*count/n),round(dx*count/n)
        vs={k:top(m,o[0],nv) for k,o in priority.items()}
        elig={k:np.r_[(m-v)*b['eligible'][:,0],v*b['eligible'][:,1]] for k,v in vs.items()}
        cap=min(nx,min(z.sum() for z in elig.values()))
        caps+=int(cap<nx)
        for k,v in vs.items():
            x=top(elig[k],priority[k][1],cap)
            assert v.sum()==nv and x.sum()==cap
            off,on=x[:n],x[n:]
            rows,matrices=sparse[k]
            net=sum(w[ids]@M for w,ids,M in zip((m-v-off,off,v-on,on),rows,matrices))
            if not j:
                r=plans[k][-1]
                assert np.array_equal(v,r[0]) and np.array_equal(off+on,r[1])
                assert np.array_equal(net,(hits(banks.get(k,b),*r)-b['ref']).sum(0))
                continue
            effects[k].append(100*net/count)
    out=dict(reps=reps,caps=caps)
    ref=np.array(effects['main'])
    for k,v in effects.items():
        a=np.array(v)
        win=a.min(1)>0
        delta=(ref-a).mean(1)
        out[k]=dict(all5=float(win.mean()),freq=(a>0).mean(0).tolist(),
            main_minus_pp95=np.percentile(delta,[2.5,97.5]).tolist(),
            net_wins=int((ref.min(1)>0).sum()-win.sum()))
    return out

def evaluate_one(ds):
    b=data(ds)
    nm=names(ds,b)
    plans=scores(ds,b,nm)
    core=hits(b,*plans['main'][-1])
    output={}
    for k,p in plans.items():
        h=hits(b,*p[-1])
        d=core-h
        output[k]=dict(**summary(ds,b,p[-1]),vs_main=dict(fixes_by_main=(d>0).sum(0).tolist(),
            breaks_by_main=(d<0).sum(0).tolist(),effect_pp=pp(d)),
            V_swaps=int((plans['main'][-1][0]!=p[-1][0]).sum()//2),
            X_swaps=int((plans['main'][-1][1]!=p[-1][1]).sum()//2))
    print(ds,'net',output['main']['net'],flush=True)
    boot=resample(ds,b,{k:plans[k] for k in ('previous','main','posterior','no_SL','no_plan','reactive')})
    print(ds,[(k,round(v['all5'],4)) for k,v in boot.items() if isinstance(v,dict)],flush=True)
    return dict(observed=output,bootstrap=boot,subsets={k[5:]:(core-b['ref'])[mask].sum(0).tolist() for k,mask in b.items() if k.startswith('mask_')})

if __name__=='__main__':
    out={}
    for ds in ['yfcc4k',DEV,'yfcc26k']:
        out[ds]=evaluate_one(ds)
        save('confirmation.json',out)
