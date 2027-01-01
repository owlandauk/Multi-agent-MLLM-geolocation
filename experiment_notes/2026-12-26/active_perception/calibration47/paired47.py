"""Exploratory paired replication on existing images, new pilot draws."""
from supported47 import *
from check import bootstrap
from v37_data import take
from candidate_stop37 import cost
def compare(ds,seeds=range(700,748)):
    b,p=source(ds);t=outcome(ds)
    new,changed,oracle=evaluation(ds)
    rows=[];expansion=[];rescued=[];gap=[];unique=[]
    n,v=CAP[ds]
    cap11=2*take(b.q[3],b.i>=0,b.tie,v)+b.paid
    assert budget(cap11)==CAP[ds]
    for seed in seeds:
        w=plan(ds,seed)
        m=solve(ds,w)
        arms={'plan':m,'myopic':replay(b,p,w,PRICES,CAP[ds],depth=1,chunk=256)[0],
              'static':static(ds,w),'random':np.random.default_rng(seed).permutation(m)}
        alt=w.tables.one-np.maximum(w.tables.one[:,::-1],0.)
        rival=NS(**(vars(w)|dict(tables=NS(**(vars(w.tables)|dict(two=alt))))))
        arms['one_adv']=solve(ds,rival)
        prev=components(ds,seed)
        u=solve(ds,reprice(prev,np.zeros(2)))
        q=solve(ds,policy(ds,prev,direction=1,center=True))
        assert all(budget(k)==CAP[ds] for k in arms.values())
        assert all(np.all(k[w.pilot]>=2) for key,k in arms.items() if key!='random')
        y={k:new[mask,b.i] for k,mask in arms.items()}
        y.update(v46=t['11'][m,b.i],v45=t['11'][q,b.i],v44=t['v44'][u,b.i],v43=t['v43'][u,b.i],
                 C11cap=t['C11'][cap11,b.i],C11matched=t['C11'][m,b.i])
        rows.append(y)
        expansion.append((oracle[m,b.i]-t['oracle'][m,b.i]).sum(0))
        gap.append((oracle[m,b.i]-y['v46']).sum(0))
        rescued.append([changed[m,b.i].sum(),((y['plan']>y['v46'])[:,2]).sum(),((y['plan']<y['v46'])[:,2]).sum()])
        unique.append(y['plan'].tobytes())
    names=['plan','v46','myopic','one_adv','static']
    z=shared_rates(ds,rows,names,100000 if ds=='disjoint' else 4000)
    print(ds,'N,V',budget(m),'estimated',round(cost(m),3),'unique',len(set(unique)),'joint',names,
          (z>.8).sum(0),np.percentile(z,[0,50,100],axis=0).round(5),flush=True)
    print('oracle growth',np.mean(expansion,0).round(2),'gap',np.mean(gap,0).round(2),'switch/200 fix/break',np.mean(rescued,0).round(2),flush=True)
    for k in rows[0]:
        if k=='plan':continue
        d=np.stack([r['plan']-r[k] for r in rows])
        g=d.mean(0)
        ci=bootstrap({'plan':g,'zero':0*g},b.group,['zero'],reps=4000)[:,0]
        print(k,'W/T/L',[int((np.sign(d.sum((1,2)))==i).sum()) for i in [1,0,-1]],
              'net',g.sum(0).round(2),'95% total',np.percentile(ci.sum(1),[2.5,97.5]).round(2),
              '200',np.percentile(ci[:,2],[2.5,97.5]).round(2),flush=True)
if __name__=='__main__':
    for ds in sys.argv[1:] or ['disjoint','im2gps3k','yfcc4k','complete']:compare(ds)
