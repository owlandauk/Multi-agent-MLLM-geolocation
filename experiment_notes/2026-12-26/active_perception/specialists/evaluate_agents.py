"""Exploratory paired pilot. Labels enter only after actions and rankings are fixed."""
from policy import *
from cache43 import hit
from analyze43 import paired
from inventory import save
from collections import Counter
import argparse

def compare(ds,sets,cost,new):
    v,p,t=sets[ds]
    w,h,_=sets[next(k for k in sets if k!=ds)]
    actions=ALL if new else BASIC
    unguarded=forecast(w,h,v,actions)
    cap=min(2.*len(v.i),float(COST[v.mask].sum()))
    loose=route(v,p,unguarded,cost,cap)
    v.defaults=guard_memory(w,h,v)
    w.defaults=v.defaults
    bank=forecast(w,h,v,actions)
    n=len(v.i)
    plan=route(v,p,bank,cost,cap)
    arms=dict(plan=plan,unguarded=loose,myopic=route(v,p,bank,cost,cap,depth=1),
              no_zoom=route(v,p,forecast(w,h,v,tuple(a for a in actions if a!='plan')),cost,cap),
              pooled=route(v,p,forecast(w,h,v,actions,False),cost,cap))
    if new:arms['prior_tools']=route(v,p,forecast(w,h,v,BASIC),cost,cap)
    for k,sl,dst in [('noSL',False,True),('noDST',True,False)]:
        arms[k]=execute(v,p,plan.paths,cost,sl,dst)
    mix=np.random.default_rng(433).permutation(n)
    uncertain=1-(geo(v.initial,v.base[:,None])<=200).mean(1)
    seq=np.argsort([-cost[a]-cost[b] for a,b in plan.paths],kind='stable')
    rank=np.empty_like(seq);rank[np.argsort(-uncertain,kind='stable')]=seq
    for name,ids in [('shuffle',mix),('conflict',rank)]:
        arms[name]=execute(v,p,[plan.paths[i] for i in ids],cost)
        assert abs(arms[name].spend-plan.spend)<1.e-6
    # Same path inventory, assigned without feedback from this image.
    paths=list(Counter(plan.paths))
    count=Counter(plan.paths)
    q=np.column_stack([bank[a][:,:,1+options(actions,a).index(b)].sum(1) if a!=STOP else np.zeros(n) for a,b in paths])
    fixed=[None]*n
    for idx in np.argsort(-q.ravel(),kind='stable'):
        i,j=divmod(idx,len(paths))
        if fixed[i] is None and count[paths[j]]:
            fixed[i]=paths[j];count[paths[j]]-=1
    arms['static']=execute(v,p,fixed,cost)
    assert abs(arms['static'].spend-plan.spend)<1.e-6
    for name in arms:assert arms[name].spend<=cap+1.e-6
    # Single-tool screen is diagnostic only. It can exceed the batch cap.
    for a in p.views:
        path=('plan',a) if a=='zoom' else (a,STOP)
        arms['only_'+a]=execute(v,p,[path]*n,cost)
    if new:
        for a in AGENTS:
            # Replan without this specialist, keeping the aggregate cap.
            reduced=tuple(k for k in actions if k!=a)
            arms['without_'+a]=route(v,p,forecast(w,h,v,reduced),cost,cap)
            # Fixed-trajectory evidence deletion is diagnostic only.
            paths=[tuple(STOP if k==a else k for k in ab) for ab in plan.paths]
            arms['mask_'+a]=execute(v,p,paths,cost)
    hits={k:hit(o.pos,t.gt) for k,o in arms.items()}
    hits.update(base=hit(v.base,t.gt),v43=hit(p.branches[v.i,v.mask],t.gt),seven=t.seven,eight=t.eight)
    keys=list(hits)
    draws=paired(v.group,np.stack([hits['plan']-hits[k] for k in keys],axis=1))
    result={}
    for j,k in enumerate(keys):
        d=hits[k]-hits['base']
        row=dict(hits=hits[k].sum(0).tolist(),fix=(d>0).sum(0).tolist(),breaks=(d<0).sum(0).tolist(),
                 net=int(d.sum()),plan_advantage=int((hits['plan']-hits[k]).sum()),
                 ci=np.percentile(draws[:,j].sum(1),[2.5,97.5]).tolist())
        if k in arms:
            o=arms[k]
            row.update(seconds=BASE+o.spend/n,calls=dict(Counter(a for path in o.paths for a in path if a!=STOP)),
                       changed=int((geo(o.pos,v.base)>.001).sum()))
        if k.startswith(('without_','mask_')):
            row['extra_fixes']=(hits['plan']>hits[k]).sum(0).tolist()
            row['extra_breaks']=(hits['plan']<hits[k]).sum(0).tolist()
        if k.startswith('only_'):
            a=k[5:]
            q=p.views[a]
            row['responded']=int(np.isfinite(q).all(2).any(1).sum())
            if q.shape[1]==1:
                raw=hit(np.where(np.isfinite(q[:,0]),q[:,0],v.base),t.gt)
                row['raw_fix']=(raw>hits['base']).sum(0).tolist()
                row['raw_break']=(raw<hits['base']).sum(0).tolist()
                row['unique_vs_full_zoom']=((raw>hits['base'])&(hit(p.full,t.gt)==0)&(hit(p.guided,t.gt)==0)).sum(0).tolist()
        result[k]=row
        print(ds,k,row['hits'],row['net'],row.get('changed',''),round(row.get('seconds',0),2),row.get('calls') if k=='plan' else '',flush=True)
    label='gpu' if new else 'offline'
    np.savez_compressed(HERE/(ds+'_'+label+'.npz'),ids=v.ids,paths=plan.paths,actions=actions,values=plan.q,
                       selected=plan.selected,position=plan.pos,scores=plan.scores,conflict=plan.conflict)
    del v.defaults,w.defaults
    return dict(groups=len(set(v.group)),cap=cap,results=result,
                joint=float((draws[:,-2:]>0).all((1,2)).mean()))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu-cache',action='store_true')
    new=parser.parse_args().gpu_cache
    sets,cost=inputs(new)
    summary={ds:compare(ds,sets,cost,new) for ds in sets}
    save(HERE/('gpu.json' if new else 'offline.json'),summary)
