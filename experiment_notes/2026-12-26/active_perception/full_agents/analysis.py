"""Training-free two-step replay. Counterfactual outputs are accessed only for evaluation."""
from data import OUT,build,collection
from policy import (AGENTS,BASIC,ALL,BASE,COST,RADII,STOP,NS,route,execute,forecast,
                    options,geo,guard_memory)
from inventory import save
from cache43 import hit
from analyze43 import paired
from collections import Counter
import numpy as np

def defaults(w,p,v):
    # Same cross-photographer radius as pilot, without a 14000^2 allocation.
    keep=~(np.isin(w.group,v.group)|np.isin(w.ids,v.ids))
    pool=np.concatenate([w.initial[:,:6],p.full[:,None]],axis=1)[keep]
    groups=np.broadcast_to(w.group[keep,None],pool.shape[:2]).ravel()
    x=pool.reshape(-1,2)
    order=np.argsort(x[:,0])
    order=order[np.isfinite(x[order]).all(1)]
    x=x[order];g=groups[order]
    mask=np.zeros(len(x),bool)
    low=np.searchsorted(x[:,0],x[:,0]-.005)
    high=np.searchsorted(x[:,0],x[:,0]+.005,'right')
    for j,(l,r) in enumerate(zip(low,high)):
        if r-l>1:
            mask[j]=np.any((g[l:r]!=g[j])&(geo(x[l:r],x[j])<=.5))
    return np.unique(x[mask],axis=0)

def restrict(model,exclude=(),no_zoom=False):
    # Preserve the conditional observation tables. Only remove unavailable actions.
    actions=tuple(a for a in model if a not in exclude)
    out={}
    for a in actions:
        prev=options(tuple(model),a)
        ids=[0]+[1+prev.index(b) for b in options(actions,a)]
        out[a]=model[a][:,:,ids].copy()
        if no_zoom and a=='plan':out[a][:,:,-1]=-out[a][:,:,0]*2
    return out

def matched(v,p,ref,bank,cost):
    n=len(v.i)
    paths=list(Counter(ref.paths));count=Counter(ref.paths)
    q=np.column_stack([bank[a][:,:,1+options(tuple(bank),a).index(b)].sum(1) if a!=STOP else np.zeros(n) for a,b in paths])
    fixed=[None]*n
    for idx in np.argsort(-q.ravel(),kind='stable'):
        i,j=divmod(idx,len(paths))
        if fixed[i] is None and count[paths[j]]:
            fixed[i]=paths[j];count[paths[j]]-=1
    mix=np.random.default_rng(433).permutation(n)
    uncertain=1-(geo(v.initial,v.base[:,None])<=200).mean(1)
    seq=np.argsort([-cost[a]-cost[b] for a,b in ref.paths],kind='stable')
    rank=np.empty_like(seq);rank[np.argsort(-uncertain,kind='stable')]=seq
    arms={'static':execute(v,p,fixed,cost)}
    for name,ids in [('shuffle',mix),('conflict',rank)]:
        arms[name]=execute(v,p,[ref.paths[i] for i in ids],cost)
    for o in arms.values():
        assert Counter(o.paths)==Counter(ref.paths) and abs(o.spend-ref.spend)<1.e-6
    return arms

def plan_all(v,p,w,h,cost,cap):
    # No truth, model comparisons or historical V43 routing are passed to decisions.
    v.defaults=w.defaults=defaults(w,h,v)
    bank=forecast(w,h,v,ALL)
    plan=route(v,p,bank,cost,cap)
    arms=dict(plan=plan,myopic=route(v,p,bank,cost,cap,depth=1),
          no_zoom=route(v,p,restrict(bank,no_zoom=True),cost,cap),
          no_planner=route(v,p,restrict(bank,['plan']),cost,cap),
          no_specialists=route(v,p,restrict(bank,AGENTS),cost,cap),
          pooled=route(v,p,forecast(w,h,v,ALL,False),cost,cap))
    arms.update(matched(v,p,plan,bank,cost))
    for k,sl,dst in [('noSL',False,True),('noDST',True,False)]:
        arms[k]=execute(v,p,plan.paths,cost,sl,dst)
    for a in p.views:
        arms['without_'+a]=arms['no_zoom'] if a=='zoom' else route(v,p,restrict(bank,[a]),cost,cap)
        # Evidence deletion on paid paths, diagnostic only.
        paths=[tuple(STOP if k==a else k for k in ab) for ab in plan.paths]
        arms['mask_'+a]=execute(v,p,paths,cost)
    for name,o in arms.items():
        assert o.spend<=cap+1.e-6 and np.isfinite(o.pos).all()
        assert all('zoom' not in path or path==('plan','zoom') for path in o.paths)
    # Diagnostic all-image queries do not count as deployable policies.
    for a in p.views:
        path=('plan',a) if a=='zoom' else (a,STOP)
        arms['only_'+a]=execute(v,p,[path]*len(v.i),cost)
    del v.defaults,w.defaults
    return arms

def count(a):return a.sum(0).tolist()
def delta(new,old):
    return dict(fix=count(new>old),harm=count(new<old),net=count(new.astype(int)-old.astype(int)))

def diagnostic(v,p,t,arms,hits):
    # Oracle coverage measures remaining headroom only. No decisions use it.
    def cover(points):
        dist=geo(points,t.gt[:,None])
        return (dist[:,:,None]<=RADII).any(1)
    initial=cover(v.initial)|(hits['base']>0)
    raw={a:cover(q) for a,q in p.views.items()}
    pool=initial|np.logical_or.reduce(list(raw.values()))
    bought=initial.copy()
    plan=arms['plan']
    for a,c in raw.items():bought|=c&np.array([a in path for path in plan.paths])[:,None]
    miss=hits['plan']==0
    lost={'no_candidate':miss&~pool,'not_queried':miss&pool&~bought,'not_selected':miss&bought}
    assert np.array_equal(sum(lost.values()),miss)
    # Same-error pairs among jointly responding specialists; conditional on both wrong.
    agents={};error_pairs={};by_cue={};cases={}
    baseline=hits['base']
    for a,c in raw.items():
        q=p.views[a]
        valid=np.isfinite(q).all(2).any(1)
        other=initial|np.logical_or.reduce([h for k,h in raw.items() if k!=a])
        unique=c&~other
        single=hits['only_'+a]
        row=dict(responded=int(valid.sum()),new_candidate=count(c&~initial),unique_candidate=count(unique),
                 single=delta(single,baseline),incremental=delta(hits['plan'],hits['without_'+a]),
                 evidence_only=delta(hits['plan'],hits['mask_'+a]))
        if a in t.status:row['status']=dict(Counter(t.status[a].tolist()))
        if q.shape[1]==1:
            one=np.where(valid[:,None],c,baseline)
            row['raw_with_abstention']=delta(one,baseline)
            row['unique_vs_full_and_zoom']=count(c&~raw['full']&~raw['zoom']&(baseline==0))
            for b,d in raw.items():
                if a>=b or p.views[b].shape[1]!=1:continue
                qb=p.views[b][:,0]
                joint=valid&np.isfinite(qb).all(1)
                wrong=joint[:,None]&~c&~d
                near=(geo(q[:,0],qb)<=25)[:,None]
                error_pairs[a+'+'+b]=dict(both_answer=int(joint.sum()),both_wrong=count(wrong),same_wrong_25km=count(near&wrong))
        agents[a]=row
        cases[a]=dict(unique=unique,single=single,raw=c)
    for label,mask in [(str(r),p.cue==j) for j,r in enumerate(['none','text','road','building','landscape'])]+[
            ('confident_wrong',(geo(v.initial,v.base[:,None])<=200).sum(1)>=5),
            ('dispersed',(geo(v.initial,v.base[:,None])<=200).sum(1)<=2)]:
        if label=='confident_wrong':mask=mask&(baseline[:,2]==0)
        by_cue[label]=dict(n=int(mask.sum()),base=count(baseline[mask]),
            agents={a:delta(hits['only_'+a][mask],baseline[mask]) for a in raw})
    return dict(agents=agents,pairs=error_pairs,cues=by_cue,remaining={k:count(m) for k,m in lost.items()}),lost,cases

def evaluate(ds,sets,cost):
    v,p,t=sets[ds]
    w,h,_=sets[next(k for k in sets if k!=ds)]
    n=len(v.i)
    cap=min(2.*n,float(COST[v.mask].sum()))
    # Remove legacy route metadata once the aggregate wall-time limit is known.
    def visible(x):return NS(**{k:getattr(x,k) for k in ('initial','base','group','ids','i')})
    arms=plan_all(visible(v),p,visible(w),h,cost,cap)
    hits={k:hit(o.pos,t.gt) for k,o in arms.items()}
    hits.update(base=hit(v.base,t.gt),v43=hit(p.branches[v.i,v.mask],t.gt),seven=t.seven,eight=t.eight)
    diag,lost,cases=diagnostic(v,p,t,arms,hits)
    keys=list(hits)
    draws=paired(v.group,np.stack([hits['plan']-hits[k] for k in keys],axis=1))
    results={}
    for j,k in enumerate(keys):
        d=draws[:,j]
        row=dict(hits=count(hits[k]),vs_base=delta(hits[k],hits['base']),plan_minus=delta(hits['plan'],hits[k]),
                 ci_total=np.percentile(d.sum(1),[2.5,97.5]).tolist(),
                 ci_per_scale=np.percentile(d,[2.5,97.5],axis=0).tolist(),
                 joint_plan_win=float((d>0).all(1).mean()))
        if k in arms:
            o=arms[k]
            row.update(seconds=BASE+o.spend/n,calls=dict(Counter(a for path in o.paths for a in path if a!=STOP)),
                       changed=int((geo(o.pos,v.base)>.001).sum()))
        elif k=='v43':row.update(seconds=BASE+float(COST[v.mask].sum())/n)
        elif k=='base':row.update(seconds=BASE)
        results[k]=row
    joint=float((draws[:,-2:]>0).all((1,2)).mean())
    plan=arms['plan']
    np.savez_compressed(OUT/f'{ds}_{n}.npz',ids=v.ids,paths=plan.paths,actions=ALL,values=plan.q,
                       selected=plan.selected,position=plan.pos,scores=plan.scores,conflict=plan.conflict,
                       **lost,**{a+'_'+k:arr for a,row in cases.items() for k,arr in row.items()},
                       **{'hits_'+k:y for k,y in hits.items()})
    print(ds,n,results['plan']['hits'],joint,diag['remaining'],flush=True)
    return dict(groups=len(set(v.group)),cap=cap,results=results,joint=joint,**diag)

if __name__=='__main__':
    data,obs,cost=collection()
    for offset in (108,0):
        sets=build(data,obs,offset)
        result={ds:evaluate(ds,sets,cost) for ds in sets}
        save(OUT/f'results_{2000-offset}.json',dict(cost=cost,datasets=result))
