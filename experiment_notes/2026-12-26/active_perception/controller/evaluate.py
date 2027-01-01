"""Offline controller comparison. No network or GPU operations."""
from planner import *
from cache43 import hit,read,dataset,HERE
from analyze43 import paired
import argparse,sys,json

def evaluate(ds,sets,cost):
    v,p,truth=sets[ds]
    w,y,_=sets[next(k for k in sets if k!=ds)]
    # Only the single aggregate cost cap is shared from V43.
    cap=float(COST[v.mask].sum())
    bank=memory(w,y,v)
    plan=run(v,p,bank,cost,cap)
    arms=dict(plan=plan,cap_only=run(v,p,bank,cost,cap,floor=0.),myopic=run(v,p,bank,cost,cap,depth=1),
              pooled=run(v,p,bank,cost,cap,local=False))
    arms['macro']=macro_myopic(v,p,bank,cost,cap)
    arms['precommit']=precommit(v,p,bank,cost,plan)
    assert abs(arms['precommit'].spend-plan.spend)<1.e-6
    for k in ('random','conflict'):
        arms[k]=matched(v,p,plan,cost,k)
        assert abs(arms[k].spend-plan.spend)<1.e-6
    for name,sl,dst in [('noSL',False,True),('noDST',True,False)]:
        arms[name]=run(v,p,memory(w,y,v,sl,dst),cost,cap,sl=sl,dst=dst)
        arms[name+'_same']=execute(v,p,plan.a,plan.b,prices(cost),sl,dst)
    base=p.branches[v.i,v.mask]
    start=p.branches[:,0]
    # The evaluation layer alone sees labels and reference-model hits.
    hits={k:hit(a.pos,truth.gt) for k,a in arms.items()}
    hits.update(ungated=hit(ungated(v,p,plan.a,plan.b),truth.gt),
                no_read=hit(p.branches[v.i,(plan.a|plan.b)&3],truth.gt))
    hits.update(v43=hit(base,truth.gt),initial=hit(start,truth.gt),seven=truth.seven,eight=truth.eight)
    keys=[k for k in hits if k!='plan']
    draws=paired(v.group,np.stack([hits['plan']-hits[k] for k in keys],axis=1))
    print(ds,len(v.i),'hist',bank.n,'cap',round(cap,2),'value/sec',round(plan.price,7))
    print('actions N V F P Z',[(int((plan.a==k).sum()),int((plan.b==k).sum())) for k in (N,V,F,P,Z)],
          'selected',np.bincount(plan.selected,minlength=10),'paid both',np.sum(plan.b>0))
    metrics={}
    for k,h in hits.items():
        row=dict(hits=h.sum(0).tolist())
        if k in arms:
            a=arms[k]
            assert a.spend<=cap+1.e-6
            row.update(seconds=BASE+a.spend/len(v.i),calls={NAMES[j]:int(((a.a|a.b)&j>0).sum()) for j in (*ACTIONS,Z)})
        elif k=='v43':row.update(seconds=BASE+cap/len(v.i))
        if k!='plan':
            delta=hits['plan']-h
            samples=draws[:,keys.index(k)]
            row.update(delta=delta.sum(0).tolist(),ci=np.percentile(samples.sum(1),[2.5,97.5]).tolist(),
                       ci200=np.percentile(samples[:,2],[2.5,97.5]).tolist(),net=int(delta.sum()))
        metrics[k]=row
        print(k,row['hits'],round(row.get('seconds',0),2),'diff',row.get('net',0),np.round(row.get('ci',[]),1))
    rates={NAMES[a]:int((plan.a==a).sum()) for a in (0,*ACTIONS)}
    return dict(first=rates,results=metrics,price=plan.price,n=len(v.i),joint=float((draws[:,-2:]>0).all((1,2)).mean())),plan

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--exclude-pilot',action='store_true')
    args=parser.parse_args()
    if args.pilot and args.exclude_pilot:parser.error('choose only one split')
    path=HERE/'pilot216/cache' if args.pilot else HERE/'cache'
    data,cost=read(path,partial=args.pilot)
    if args.exclude_pilot:
        manifest=json.loads((HERE/'manifest.json').read_text())
        held={r['id'] for rows in manifest.values() for r in rows[:108]}
        data={k:t for k,t in data.items() if k not in held}
    n=108 if args.pilot else 1892 if args.exclude_pilot else 2000
    sets={ds:dataset(ds,data) for ds in ['im2gps3k','yfcc4k']}
    assert all(len(v.i)==n for v,_,_ in sets.values())
    result={}
    for ds in sets:
        result[ds],plan=evaluate(ds,sets,cost)
        q=np.where(np.isfinite(plan.score),plan.score,np.nan)
        np.savez_compressed(HERE/'controller'/f'{ds}_{n}.npz',ids=sets[ds][0].ids,Q=plan.first_q,
                            first=plan.a,second=plan.b,advantage=plan.second_value,
                            selected=plan.selected,score=q,position=plan.pos)
    out=HERE/'controller'/f'result_{n}.json'
    out.with_suffix('.partial').write_text(json.dumps(result,allow_nan=False))
    out.with_suffix('.partial').replace(out)
if __name__=='__main__':main()
