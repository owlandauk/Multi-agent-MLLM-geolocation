from groups12 import *
from locked13 import revise_table
def split_eval():
    ds='original';b=cohort7(ds)
    rng=np.random.default_rng(20261230)
    a,inv=np.unique(b.group,return_inverse=True)
    groups=np.array_split(rng.permutation(len(a)),10)
    p,u,_=forecast(ds)
    hits=[];ref=[];idxs=[]
    base=b.hit[b.i,five_medoid(b)]
    for ids in groups:
        j=np.flatnonzero(np.isin(inv,ids))
        x=slice12(b,j)
        pp=updated(x,p[j])
        q,now,n=route12(x,pp,u[j])
        t=np.stack([final(x,visible(x,np.full(len(j),v,bool),np.full(len(j),f,bool))) for v,f in product([0,1],repeat=2)])
        t=revise_table(x,restore(x,t))
        k=simulate(x,t,q,n)
        c=decide(visible(x))
        h=simulate(x,t,now,n)
        k2=t[2*x.v+x.paid,x.i]
        fixed=x.hit[x.i,k2]
        full=x.hit[x.i,k]
        greedy=x.hit[x.i,h]
        diff=np.column_stack([full-x.hit[x.i,c],full-fixed,full-greedy])
        hits.append(diff);idxs.append(j)
    j=np.concatenate(idxs)
    out=np.stack([m.sum(0).reshape(3,5) for m in hits])
    print('positive groups', (out.sum(2)>0).sum(0),'total hits',out.sum(0))
    values=bootstrap(np.concatenate(hits),b.group[j]).reshape(-1,3,5).mean(2)
    print('paired intervals',np.percentile(values*100/len(j),[2.5,97.5],axis=0))
if __name__=='__main__':split_eval()
