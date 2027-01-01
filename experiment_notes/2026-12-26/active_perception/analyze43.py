"""Fixed protocol, one paired resampling over photographers per comparison."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from cache43 import HERE,read,dataset,diagnostic,hit,geo,ARMS
from memory43 import initial,schedule,learn,redeem,BASE,COST

def paired(group,diff,reps=4000):
    _,g=np.unique(group,return_inverse=True)
    total=g.max()+1
    x=np.zeros((total,*diff.shape[1:]))
    np.add.at(x,g,diff)
    rng=np.random.default_rng(430013)
    out=[]
    for j in range(0,reps,100):
        batch=min(reps-j,100)
        idx=rng.integers(total,size=(batch,total))
        count=np.bincount((idx+total*np.arange(batch)[:,None]).ravel(),minlength=batch*total)
        out.append((count.reshape(batch,total)@x.reshape(total,-1)).reshape(batch,*diff.shape[1:]))
    return np.concatenate(out)

def evaluate(ds,allsets,cost):
    v,p,t=allsets[ds]
    other=next(d for d in allsets if d!=ds)
    mem=learn(*allsets[other][:2],v)
    arms=schedule(v,p,cost,mem)
    old=p.branches[v.i,v.mask]
    # Identical intervention on fixed V43 to measure causal effects of the
    # candidate source. Diagnostic only: this screen-all arm exceeds deployment cost.
    equal={}
    for arm in ARMS:
        q=getattr(p,arm)
        accept,_=redeem(v.initial,old,q)
        equal[arm]=np.where(accept[:,None],q,old)
    diagnostic(ds,v,p,t)
    base=hit(old,t.gt)
    bcost=BASE+COST[v.mask].mean()
    d={k:hit(a.pos,t.gt) for k,a in arms.items()}
    for key,a in arms.items():
        assert a.cost<=bcost+1.e-7
        print(ds,key,'screen/read/full',a.screen.sum(),a.read.sum(),a.full.sum(),
              'seconds',round(a.cost,3),'vs frozen', (d[key]-base).sum(0))
    print('V43 estimated seconds',round(bcost,3),'memory rows',mem.n)
    eq={k:hit(q,t.gt) for k,q in equal.items()}
    stats={}
    for k,h in eq.items():
        print('all-images diagnostic (no cap)',k,'accept',np.count_nonzero(geo(old,equal[k])>0),
              'fix/break',(h>base).sum(0),(h<base).sum(0),'delta',(h-base).sum(0))
    print('guided recovery when V43 missed 200 km, by paid clue type')
    for j in range(5):
        sel=p.cue==j
        print(j,sel.sum(),[(int((hit(getattr(p,k)[sel],t.gt[sel])[:,2]>base[sel,2]).sum())) for k in ARMS])
    tests={f'guided_vs_{k}':hit(p.guided,t.gt)-hit(getattr(p,k),t.gt) for k in ['random','full']}
    tests.update({f'accepted_vs_{k}':eq['guided']-eq[k] for k in ['random','full']})
    tests['accepted_vs_frozen']=eq['guided']-base
    tests.update({f'bellman_vs_{k}':d['bellman']-h for k,h in dict(d,frozen=base,seven=t.seven,eight=t.eight).items() if k!='bellman'})
    arr=np.stack(list(tests.values()),1)
    draws=paired(v.group,arr)
    for j,key in enumerate(tests):
        values=draws[:,j]
        delta=arr[:,j].sum(0)
        ci=np.percentile(values[:,2],[2.5,97.5])
        total=np.percentile(values.sum(1),[2.5,97.5])
        print(key,delta,'200 CI',ci.round(1),'net',delta.sum(),'net CI',total.round(1),flush=True)
        stats[key]=dict(delta=delta.tolist(),ci200=ci.tolist(),net_ci=total.tolist())
    print('joint vs 7B/8B',np.mean((draws[:,-2:]>0).all((1,2))))
    np.savez_compressed(HERE/(ds+'_policy.npz'),ids=v.ids,**{k+'_'+tag:getattr(a,tag) for k,a in arms.items() for tag in ['pos','screen','read','full','m']})
    return stats

if __name__=='__main__':
    data,cost=read(HERE/'cache')
    print('cost seconds',cost)
    allsets={ds:dataset(ds,data) for ds in ['im2gps3k','yfcc4k']}
    assert all(len(s[0].i)==2000 for s in allsets.values())
    results={ds:evaluate(ds,allsets,cost) for ds in allsets}
    result=HERE/'analysis.json'
    tmp=result.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(metrics=results,cost=cost),allow_nan=False))
    tmp.replace(result)
