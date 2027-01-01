"""Paired bootstrap of the last scheduling decision, re-running both budgets."""
from dv_replay import *
from dv_decision import correction_values,net
from belief import backup
import hashlib,os

MODES=('candidate','plan','neutral','consensus','agreement','moves','independent',
       'unconditioned','gross','only','bellman')
def scores(f):
    r=second_stage(*f)
    val=correction_values(*f[:5])
    base=r['plan']
    m=Horizon(f[0][:,:7,:7],f[2])
    gain=m.decide(f[0][:,7,:7],np.diagonal(f[0],axis1=1,axis2=2)[:,7]<1.e5)[0]
    return np.stack([base+net(val['mixed']),base,r['neutral'],r['consensus'],r['agreement'],r['moves'],
        base+net(val['clean']),base+net(val['before']),base+val['mixed'][:,0]/5,net(val['mixed']),gain],axis=-1),val

def plan(b):
    n=len(b.i)
    rows=[scores(feat(b,np.full(n,j,bool))) for j in (0,1)]
    ranks=np.stack([r[0] for r in rows],axis=1)
    pairs={k:np.stack([r[1][k] for r in rows],axis=1) for k in rows[0][1]}
    return ranks,pairs

def point(b,ranks,pairs):
    i=b.i
    v=pick(b,b.vscore,np.ones(len(i),bool),int(b.vquota))
    eligible=b.eligible[i,v.astype(int)]
    pool=pick(b,b.prior[i,v.astype(int)],eligible,int(b.xquota))
    rank=ranks[i,v.astype(int)]
    call=np.array([pick(b,t,pool,b.limit) for t in rank.T])
    assert np.all(call.sum(1)==b.limit)
    delta=b.out[v*2+1,i]-b.out[v*2,i]
    x=call[0]
    actual=np.stack([(delta>0).sum(1),(delta<0).sum(1)],axis=1)
    diag=dict(swaps=[int((x&~j).sum()) for j in call],
              observed=actual[x].sum(0).tolist(),
              forecast={k:p[i,v.astype(int)][x].sum(0).tolist() for k,p in pairs.items()},
              changed=int(np.any(delta[x],axis=1).sum()),
              coarse=[int((delta[x,4]>0).sum()),int((delta[x,4]<0).sum())],
              plus=(delta[x]>0).sum(0).tolist(),minus=(delta[x]<0).sum(0).tolist())
    # Compare upper and lower quintiles of the ex-ante score. No labels enter ranking.
    p=pairs['mixed'][i,v.astype(int)]
    ids=np.flatnonzero(pool)
    order=ids[np.lexsort((b.tieid[ids],-net(p)[ids]))]
    diag['by_quintile']=[np.r_[len(j),actual[j].sum(0),p[j].sum(0)].tolist() for j in np.array_split(order,5)]
    return (b.out[2*v+call,i]-b.med).mean(1)*100,diag


def replay(b,ranks,reps=4000):
    seed=30001228
    n=len(b.i)
    _,g=np.unique(b.group,return_inverse=True)
    ng=int(g.max()+1)
    vo=np.lexsort((b.tieid,-b.vscore))
    t=np.tile(b.tieid,2)
    def order(s):return np.lexsort((t,-s.T.ravel()))
    po=order(b.prior)
    orders=[order(s) for s in ranks.transpose(2,0,1)]
    el=b.eligible.T.ravel()
    stop=(b.out[::2]-b.med).reshape(2*n,5)
    delta=(b.out[1::2]-b.out[::2]).reshape(2*n,5)
    ib=np.flatnonzero(stop.any(1))
    ix=np.flatnonzero(delta.any(1))
    stop=stop[ib].astype(int)
    delta=delta[ix].astype(int)
    places=[np.argsort(o)[ix] for o in orders]
    rng=np.random.default_rng(seed)
    draws=np.empty((reps+1,len(MODES),5))
    for j in range(reps+1):
        m=np.ones(n,int) if not j else np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        count=int(m.sum())
        v=take(m,vo,round(int(b.vquota)*count/n))
        w=np.concatenate([m-v,v])
        pool=take(w*el,po,round(int(b.xquota)*count/n))
        x=round(b.limit*count/n)
        assert pool.sum()>=x
        base=w[ib]@stop
        got=pool[ix]
        for k,o in enumerate(orders):
            end=pool[o].cumsum()[places[k]]
            draws[j,k]=100*(base+np.minimum(got,np.maximum(0,x+got-end))@delta)/count
    return draws

def run(name,combos):
    folder=CACHE/name
    folder.mkdir(exist_ok=True)
    for c in combos:
        b=setup(name,c)
        ranks,values=plan(b)
        point_delta,diag=point(b,ranks,values)
        d=replay(b,ranks)
        assert np.allclose(d[0],point_delta)
        with np.load(ref.OUT/name/(c+'.npz')) as z:
            prev=z['d']
            # Exact replay of the archived planner and matched-V flat rule.
            for new,old in [(1,0),(2,2)]:
                assert np.allclose(d[:,new],prev[:,old])
        np.savez_compressed(folder/(c+'.npz'),d=d,diag=json.dumps(diag),tie=b.tie,group=b.group,n=len(b.i),X=b.limit,V=int(b.vquota))
        print(name,c,flush=True)


def summarize(name):
    rows=[];diags=[]
    folder=CACHE/name
    for c in COMB:
        with np.load(folder/(c+'.npz')) as z:
            if rows:assert np.array_equal(group,z['group']) and np.array_equal(tie,z['tie'])
            group,tie=z['group'],z['tie']
            rows.append(z['d']);diags.append(json.loads(str(z['diag'])))
            n,X,V=map(int,(z['n'],z['X'],z['V']))
    d=np.mean(rows,axis=0)
    def summary(a):
        return dict(point=a[0].tolist(),pp=float(a[0].mean()),win5=float((a[1:].min(1)>1.e-10).mean()),
            ci=np.percentile(a[1:].mean(1),[2.5,97.5]).tolist(),
            ci2500=np.percentile(a[1:,4],[2.5,97.5]).tolist(),
            win=float((a[1:].mean(1)>1.e-10).mean()))
    out=dict(n=n,V=V,X=X,groups=len(np.unique(group)),q5=summary(d[:,0]),frozen=summary(d[:,1]),
        ratios={k:summary(d[:,0]-d[:,j]) for j,k in enumerate(MODES) if j},
        per_combo=[summary(a[:,0])['win5'] for a in rows],
        better=[int(sum((r[0,0]-r[0,j]).mean()>1.e-10 for r in rows)) for j in range(len(MODES))])
    out.update({k:np.mean([a[k] for a in diags],axis=0).tolist() for k in diags[0] if k!='forecast'})
    out['forecast']={k:np.mean([a['forecast'][k] for a in diags],axis=0).tolist() for k in diags[0]['forecast']}
    (folder/'paired.json').write_text(json.dumps(out))
    print(name,out['q5']['win5'],out['ratios']['neutral']['pp'],out['ratios']['plan']['pp'],flush=True)
    return out

if __name__=='__main__':
    if sys.argv[2:]==['summary']:summarize(sys.argv[1])
    else:
        run(sys.argv[1],sys.argv[2:] or COMB)
        if len(sys.argv)==2:summarize(sys.argv[1])
