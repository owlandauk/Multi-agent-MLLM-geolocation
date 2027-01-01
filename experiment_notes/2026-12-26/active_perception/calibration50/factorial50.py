"""Full online 2x2x2 ablation, fixing the paid pilot design and donor world."""
from decoder50 import *
from factor46 import purchases,metrics,product
from candidate_stop37 import cost
def factor(ds,seed=1100):
    b=source(ds)[0];t=table50(ds)[0]
    arms={}
    for sl,dst in product(range(2),repeat=2):
        for depth,m in purchases(ds,seed,sl,dst):
            if sl and dst:
                h=t[m,b.i];prob=table50(ds)[1][m,b.i,1]
            else:
                q,_,posterior=output(ds,m,sl,dst,True)
                h=hits(ds,q);prob=posterior[:,1]
            key=f'{sl}{dst}{depth}'
            arms[key]=(h,np.array(metrics(prob,h)),m)
    assert len(set(budget(m) for h,e,m in arms.values()))==1
    assert len(set(cost(m) for h,e,m in arms.values()))==1
    np.testing.assert_array_equal(arms['111'][2],solve(ds,plan(ds,seed)))
    print(ds,'cap',CAP[ds],'total',{k:int(h.sum()) for k,(h,e,m) in arms.items()},flush=True)
    for j,f in enumerate(['SL','DST','POMDP']):
        pairs=[(k,k[:j]+'0'+k[j+1:]) for k in arms if k[j]=='1']
        d=np.stack([arms[a][0]-arms[c][0] for a,c in pairs])
        cal=np.stack([arms[a][1]-arms[c][1] for a,c in pairs])
        g=d.mean(0)
        ci=bootstrap({'plan':g,'ref':0*g},b.group,['ref'],reps=8000)[:,0] if g.any() else np.zeros((1,5))
        print(f,'avg',g.sum(0),'95%total',np.percentile(ci.sum(1),[2.5,97.5]).round(2),
              '200 fix/break',[(d[:,:,2]==r).sum(1).mean().item() for r in (1,-1)],
              '200 Brier,ECE',cal[:,:,2].mean(0).round(5),'full-minus-off',d[-1].sum(0),flush=True)
if __name__=='__main__':
    for ds in sys.argv[1:] or ('disjoint','im2gps3k','yfcc4k','complete'):factor(ds)
