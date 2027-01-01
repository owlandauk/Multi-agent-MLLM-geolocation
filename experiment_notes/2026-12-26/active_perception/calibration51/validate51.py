"""Fresh seed confirmation of a fixed 25 percent V reduction. No extra N calls."""
from innovation51 import *
K=(100,75)
def masks(ds,w):
    n,v=w.tables.one.T
    z=w.tables.later[1];p=w.p[1];h=w.first[1]
    # An unobserved follow-up should not receive more credit than the
    # stand-alone address until a specific reply provides a positive surprise.
    conservative=z-np.maximum(0,(p*z).sum(1)-v)[:,None]
    q=lower(h+np.maximum(0,conservative),p,.1)-np.maximum(v,0)
    out={k:run(ds,w,score,conservative,K) for k,score in
         [('plan',q),('myopic',n),('adv',n-np.maximum(v,0))]}
    out['previous']=run(ds,w,w.tables.two[:,0],z,K)
    out['static']=program(ds,w,n,quotas(ds,K),False)
    out['full']=solve(ds,w)
    out['random']=np.random.default_rng(907).permutation(out['plan'])
    assert all(budget(t)==quotas(ds,K) for k,t in out.items() if k!='full')
    assert all((t[w.pilot]>=2).all() for k,t in out.items() if k!='random')
    return out

def validate(ds,seeds=range(1400,1448)):
    b=source(ds)[0];t=table50(ds)[0];base,_,oracle=evaluation(ds)
    routes=[masks(ds,inputs48(ds,seed)) for seed in seeds]
    ours=routes[0]['plan'];full=routes[0]['full']
    print(ds,'cap',budget(ours),'old',budget(full),'est',round(cost(ours),4),'saving',round(100*(1-cost(ours)/cost(full)),2),flush=True)
    stats=[]
    for arm in ['plan','previous']:
        rows=[]
        for r in routes:
            h={k:t[m,b.i] for k,m in r.items()}
            h['plan']=h[arm]
            h['v47']=base[r['full'],b.i]
            h['v47reduced']=base[r['previous'],b.i]
            h['oracle']=oracle[r[arm],b.i]
            rows.append(h)
        keys=['plan','myopic','adv','static','full','v47','v47reduced']
        if arm=='plan':
            # Score all alternative masks under identical bootstrap draws once.
            rates=shared_rates(ds,rows,keys+['previous'],100000 if ds=='disjoint' else 6000)
            print('pass',keys+['previous'],(rates>.8).sum(0),'median',np.median(rates,axis=0).round(5),flush=True)
        col=0 if arm=='plan' else -1
        print(arm,'range',np.percentile(rates[:,col],[0,50,100]).round(5),
              'mean hits',np.mean([h['plan'].sum(0) for h in rows],0).round(2),
              'gap',np.mean([(h['oracle']-h['plan']).sum(0) for h in rows],0).round(1),flush=True)
        for key in (['myopic','adv','static','full','v47','previous'] if arm=='plan' else ['full']):
            delta=np.stack([h['plan']-h[key] for h in rows])
            d=delta.mean(0)
            ci=bootstrap({'plan':d,'ref':d*0},b.group,['ref'],reps=8000)[:,0] if d.any() else np.zeros((1,5))
            print(key,'wins',sum(delta.sum((1,2))>0),'diff',d.sum(0).round(2),'CI',np.percentile(ci.sum(1),[2.5,97.5]).round(1),
                  '200',np.percentile(ci[:,2],[2.5,97.5]).round(1),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sys.argv[1:] or ('disjoint','im2gps3k','yfcc4k','complete'):validate(ds)
