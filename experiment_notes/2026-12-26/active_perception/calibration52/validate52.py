"""Replication with a new pilot series and matched per-channel budget controls."""
from strata52 import *

def masks52(ds,seed):
    w=inputs48(ds,seed)
    r=allocate(ds,w)
    r['v51']=route(ds,w,K)['plan']
    b=source(ds)[0];rng=np.random.default_rng(seed+121212)
    n,v=quotas(ds,K)
    a=top(rng.random(len(b.i)),~w.pilot,b,n)
    c=w.pilot|top(rng.random(len(b.i)),~w.pilot,b,v-int(w.pilot.sum()))
    r['random']=a.astype(np.int8)+2*c.astype(np.int8)
    assert all(budget(t)==(n,v) and (t[w.pilot]>=2).all() for t in r.values())
    return r

def validate(ds,seeds=range(1600,1648),method=masks52):
    b=source(ds)[0];i=b.i
    masks=[method(ds,s) for s in seeds]
    t,pr,_=table50(ds);oracle=evaluation(ds)[2];c11=outcome(ds)['C11']
    rows=[];stats=[]
    for r in masks:
        h={k:t[m,i] for k,m in r.items()}
        a=r['plan'];ref=r['v51']
        h['C11']=c11[a,i]
        rows.append(h)
        gap=oracle[a,i]-h['plan']
        assert np.all(gap>=0)
        dr=h['plan']-h['v51']
        db=(pr[a,i,1]-h['plan'])**2-(pr[ref,i,1]-h['v51'])**2
        stats.append(np.r_[(a!=ref).sum(),(dr[:,2]>0).sum(),(dr[:,2]<0).sum(),db.mean(),
               gap[:,2].sum(),(oracle[ref,i,2]-h['v51'][:,2]).sum(),(a==3).sum()])
    keys=['plan','v51','myopic','adv','static','fixed']
    rates=shared_rates(ds,rows,keys,100000 if ds=='disjoint' else 6000)
    print(ds,'cap',budget(a),'est',round(cost(a),4),'pass',keys,(rates>.8).sum(0),'range',np.percentile(rates[:,0],[0,50,100]).round(5),flush=True)
    print('swap fix/break200 dBrier gaps200 both',np.mean(stats,0).round(6),flush=True)
    for k in rows[0]:
        if k=='plan':continue
        d=np.stack([h['plan']-h[k] for h in rows]);s=d.mean(0)
        ci=bootstrap({'plan':s,'r':0*s},b.group,['r'],reps=8000)[:,0] if s.any() else np.zeros((1,5))
        print(k,'WTL',[int((np.sign(d.sum((1,2)))==z).sum()) for z in [1,0,-1]],
             'net',s.sum(0).round(2),'CI',np.percentile(ci.sum(1),[2.5,97.5]).round(1),
             '200',np.percentile(ci[:,2],[2.5,97.5]).round(1),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sys.argv[1:] or sets:validate(ds)
