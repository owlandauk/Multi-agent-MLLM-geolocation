"""One fixed decoder for each policy, exactly matched query budgets, paired authors."""
from decoder50 import *
from opportunities50 import control
from candidate_stop37 import cost
from check import sha,ARCHIVE,LOCK
def compare(ds,method=None,seeds=range(1100,1148)):
    b,p=source(ds); i=b.i
    old,_,oracle=evaluation(ds)
    new,probs,change=table50(ds)
    rows=[];stats=[];hits_by=[];c11=outcome(ds)['C11']
    for seed in seeds:
        w=inputs48(ds,seed)
        base=w.tables.one;follow=w.tables.later[1]
        m=solve(ds,w)
        n=control(ds,w,w.tables.two[:,0],follow)
        arms={'plan':m if method is None else method(ds,w),
            'one_adv':control(ds,w,base[:,0]-np.maximum(0,base[:,1]),follow),
            'myopic':control(ds,w,base[:,0],follow),
            'static':static(ds,w)}
        if method is not None:arms['prior']=m
        for a in arms.values():
            assert budget(a)==CAP[ds] and np.all(a[w.pilot]>=2)
        y={k:new[a,i] for k,a in arms.items()}
        y['C11matched']=c11[arms['plan'],i]
        y['v47']=old[m,i]
        rows.append(y)
        a=arms['plan'];gain=y['plan']-old[a,i]
        brier=(probs[a,i,1]-y['plan'])**2-(probs[a,i,0]-old[a,i])**2
        stats.append([change[a,i].sum(),(gain[:,2]>0).sum(),(gain[:,2]<0).sum(),brier[:,2].mean(),
            (oracle[a,i,2]-old[a,i,2]).sum(),(oracle[a,i,2]-y['plan'][:,2]).sum(),sum(n!=m)])
        hits_by.append(gain)
    keys=['plan','v47','one_adv','myopic','static']
    r=shared_rates(ds,rows,keys,60000 if ds=='disjoint' else 4000)
    print(ds,'cap',CAP[ds],'sec',round(cost(m),3),'joint range',np.percentile(r[:,0],[0,50,100]).round(5),'passed',
          (r>.8).sum(0),'v47 median',np.median(r[:,1]).round(5),'n outcomes',len({a['plan'].tobytes() for a in rows}),flush=True)
    print('switch, fix/break, Brier, matched gaps, N-first diff',np.mean(stats,0).round(6),flush=True)
    for k in rows[0]:
        if k=='plan':continue
        d=np.stack([r['plan']-r[k] for r in rows])
        g=d.mean(0)
        ci=bootstrap({'plan':g,'ref':g*0},b.group,['ref'],reps=8000)[:,0] if g.any() else np.zeros((1,5))
        print(k,'WTL',[int((np.sign(d.sum((1,2)))==j).sum()) for j in (1,0,-1)],'net',g.sum(0).round(2),
              '95%',np.percentile(ci.sum(1),[2.5,97.5]).round(1),'200',np.percentile(ci[:,2],[2.5,97.5]).round(1),
              'nphot',len(np.unique(b.group[g[:,2]!=0])),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sys.argv[1:] or ('disjoint','im2gps3k','yfcc4k','complete'):compare(ds)
