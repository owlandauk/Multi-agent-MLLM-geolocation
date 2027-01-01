"""Check sensitivity to bootstrap Monte Carlo noise using paired draws and repeated panels."""
from cohort46 import *
from check import sha
def audit(method=plan,seeds=range(600,648),reps=100000):
    ds='disjoint';b=source(ds)[0];tab=outcome(ds);ref=load(ds)[3]
    policies=[]
    for seed in seeds:
        w=method(ds,seed)
        m1=solve(ds,w)
        m0=replay(b,source(ds)[1],w,PRICES,CAP[ds],depth=1,chunk=256)[0]
        m45=solve(ds,policy(ds,components(ds,seed),direction=1,center=True))
        m44=solve(ds,candidate(ds,seed))
        policies.append({'plan':tab['11'][m1,b.i],'v45':tab['11'][m45,b.i],'v44':tab['v44'][m44,b.i],
            'myopic':tab['11'][m0,b.i],'static':tab['11'][static(ds,w),b.i]})
    keys=list(policies[0])
    z=shared_rates(ds,policies,keys,reps=reps)
    for k,rate in zip(keys,z.T):
        print(k,'over 80%',int(sum(rate>.8)),np.percentile(rate,[0,25,50,75,100]).round(5),
              'distinct outcomes',len({a[k].tobytes() for a in policies}),flush=True)
    for k in keys[1:]:
        d=np.mean([row['plan']-row[k] for row in policies],axis=0)
        y=bootstrap({'plan':d,'anchor':d*0},b.group,['anchor'],reps=40000)[:,0]
        print(k,'gain',d.sum(0).round(2),'sum CI',np.percentile(y.sum(1),[2.5,97.5]).round(2),'200 CI',
              np.percentile(y[:,2],[2.5,97.5]).round(2),flush=True)
if __name__=='__main__':audit()
