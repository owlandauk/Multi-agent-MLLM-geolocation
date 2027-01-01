from locked14 import *
def repeats(seed):
    b=cohort7('original')
    p,u,_=forecast('original')
    results=[]
    for idx in groups(seed):
        x=slice12(b,idx)
        post=updated(x,p[idx])
        _,r=predictive(x,'original')
        q13,now13,n13=route12(x,post,u[idx])
        q,now,n=route14(x,post,u[idx],r)
        t=np.stack([final(x,visible(x,np.full(len(idx),v,bool),np.full(len(idx),f,bool))) for v,f in product([False,True],repeat=2)])
        t=revise_table(x,restore(x,t))
        def hits(q,n):return x.hit[x.i,simulate(x,t,q,n)].sum(0)
        full=hits(q,n)
        prior=hits(q13,n13)
        z=x.hit[x.i,decide(visible(x))].sum(0)
        fixed=x.hit[x.i,t[2*x.v+x.paid,x.i]].sum(0)
        results.append(np.stack([full-z,full-fixed,full-hits(now,n),prior-hits(now13,n13),full-prior]))
    out=np.stack(results)
    print(seed,'wins',(out.sum(2)>0).sum(0),'total',out.sum((0,2)),flush=True)
if __name__=='__main__':
    for s in [111,222,333,444,555]:repeats(s)
