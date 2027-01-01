"""Measure predictability of paid N clustering without selecting on subsequent V."""
from split49 import *
def score(ds,seeds=range(900,948)):
    b=source(ds)[0];n=len(b.i);r=law49(ds)
    total=np.zeros((n,5))
    for seed in seeds:
        w=inputs48(ds,seed);q,_=backup49(ds,w)
        buy=take(q,~w.pilot,b.tie,CAP[ds][0]).astype(bool)
        i=b.i[buy]
        z=event_n(b,buy)[buy]
        k=np.rint(5*score_signal(b,buy)[:,2]).astype(int)
        # Compare conditional distribution against marginal from the same donor bank.
        conditional=r[i,z];prior=(r[i]*w.p[1][i,:,None]).sum(1)
        np.testing.assert_allclose(conditional.sum(1),1.,atol=1.e-7)
        err=lambda p:((np.eye(6)[k]-p)**2).sum(1)
        total[i]+=np.column_stack([np.ones(len(i)),err(conditional),err(prior),conditional@np.arange(6),k])
    avg=total.sum(0)/total[:,0].sum()
    delta=bootstrap(dict(plan=total,zero=0*total),b.group,['zero'],reps=8000)[:,0]
    diff=(delta[:,1]-delta[:,2])/delta[:,0]
    print(ds,'conditional, marginal, mean predicted and observed cluster size',avg[1:].round(4),'delta95',np.percentile(diff,[2.5,97.5]).round(4),flush=True)
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','disjoint','complete'):score(ds)
