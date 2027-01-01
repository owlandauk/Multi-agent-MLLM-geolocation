"""Fresh random pilot draws on the same development images, not new data."""
from check import *
def repeat():
    ds='disjoint';b=source(ds)[0];t=tables(ds)
    ref=load(ds)[3];draws={}
    for seed in range(100,148):
        w=components(ds,(.05,seed))
        small=components(ds,(.025,seed))
        m=solve(ds,reprice(w,np.zeros(2)))
        tight=solve(ds,reprice(small,np.zeros(2)))
        q=policy(ds,w,direction=1,center=True)
        a,_=controls42(ds,q)
        h={'plan':t['new'][a['plan'],b.i],'seven':ref['five'],'eight':ref['eight'],
           'v44':t['v44'][m,b.i],'v43':t['old'][m,b.i],
           'fixed':t['new'][m,b.i],'small':t['new'][tight,b.i],
           'myopic':t['new'][a['myopic'],b.i],'one_adv':t['new'][a['one_adv'],b.i],
           'simple':t['new'][a['simple'],b.i]}
        keys=list(h)
        z=bootstrap(h,b.group,keys)
        against=z[:,1:3]
        for j,k in enumerate(keys):
            if k in ('seven','eight'):continue
            u=h[k]-h['v44']
            draws.setdefault(k,[]).append([(against>z[:,j:j+1]).all((1,2)).mean(),*u.sum(0),u.sum()])
    for k,row in draws.items():
        z=np.array(row)
        print(k,'over80',sum(z[:,0]>.8),'min med max',np.percentile(z[:,0],[0,50,100]).round(4),'avg delta',z[:,1:].mean(0).round(2),
              'vs plan W/T/L',[np.sum(np.sign(np.array(draws['plan'])[:,-1]-z[:,-1])==i) for i in (1,0,-1)],flush=True)
if __name__=='__main__':repeat()
