"""Audit predicted and realised correction on paid N then V paths only."""
from split49 import *
from scipy.stats import spearmanr
def paired(ds,seeds=range(900,948)):
    b=source(ds)[0];n=len(b.i)
    prob=law49(ds)
    result=[]
    index=np.zeros(n,int)
    for seed in seeds:
        w=inputs48(ds,seed);q,later=backup49(ds,w)
        m=route(ds,w,q,later)
        active=(m==3)
        idx=b.i[active];index+=active
        z=event_n(b,active)[active]
        k=np.rint(5*score_signal(b,active)[:,2]).astype(int)
        post=prob[idx,z]
        prior=(prob[idx]*w.p[1][idx,:,None]).sum(1)
        error=lambda p:((np.eye(6)[k]-p)**2).sum(1)
        result.append((idx,later[idx,z,k],w.tables.later[1][idx,z],error(post)-error(prior)))
    # These are both paid terminal branches on the same images.
    t=evaluation(ds)[0]
    h=t[3]-t[1]
    ids,a,c,e=map(np.concatenate,zip(*result))
    d=h[ids]
    u=d.mean(1)
    group=b.group[ids]
    cnt=len(seeds)
    print(ds,'V after N',round(len(ids)/cnt,2),'unique queries',len(set(ids)),
          'conditional Brier change',round(e.mean(),4),'predicted, realised per 100',np.round([100*a.mean(),100*u.mean()],3),
          '200 fixes',round((d[:,2]>0).sum()/cnt,2),'breaks',round((d[:,2]<0).sum()/cnt,2),
          'net',(d.sum(0)/cnt).round(2),flush=True)
    for name,p in [('coarse',c),('split',a)]:
        print(name,'correlation',round(spearmanr(u,p).statistic,3) if np.std(u)>0 else None,
              'per100 by quartile',np.array([100*u[x].mean() for x in np.array_split(p.argsort(),4)]).round(2))
    # Aggregate over seeds first. One author remains one independent unit.
    residual=np.zeros((n,5))
    np.add.at(residual,ids,np.stack([a-u,e,u,(d[:,2]>0)*1.,(d[:,2]<0)*1.],1))
    z=bootstrap({'plan':residual/len(ids),'ref':residual*0},b.group,['ref'],reps=8000)[:,0]
    total=np.zeros((n,5))
    total[:,0]=index/len(ids)
    weight=bootstrap({'plan':total,'ref':total*0},b.group,['ref'],reps=8000)[:,0,0]
    # Same bootstrap seed and ordering in both calls; omit empty samples.
    z=z[weight>0]/weight[weight>0,None]
    print('95% predicted excess, Brier delta, actual',np.percentile(z[:,:3],[2.5,97.5],axis=0).round(5),flush=True)
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','disjoint','complete'):paired(ds)
