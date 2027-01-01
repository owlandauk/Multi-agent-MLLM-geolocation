from levels16 import *
def change16(b,p,u,q,now,n):
    # Discount the value of a future N action when V is already likely to move
    # the current region. Strong novel observations partially resolve ambiguity.
    h=(p*u[:,:,3]).sum(1)
    prior=n[:,0]
    cost=.5+.25*selector(b,p)['agree']
    after=prior[:,None]*np.array([1.,1.,.25,.5,.5,.75,.75,1.])
    cont=(p*np.maximum(after-cost[:,None],0)).sum(1)-np.maximum(prior-cost,0)
    return now+.2*(1.-.5*h)*cont,now,np.column_stack([prior,after[b.i,obs(b)]])
def stress(seed):
    b=cohort7('original')
    p,u,_=forecast('original')
    values=[]
    for idx in groups(seed):
        x=slice12(b,idx)
        post=updated(x,p[idx])
        q,now,n=route12(x,post,u[idx])
        aq,an,ar=change16(x,post,u[idx],q,now,n)
        t=np.stack([final(x,visible(x,np.full(len(idx),v,bool),np.full(len(idx),f,bool))) for v,f in product([False,True],repeat=2)])
        c=np.stack([decide(visible(x,np.full(len(idx),v,bool),np.full(len(idx),f,bool))) for v,f in product([False,True],repeat=2)])
        t=revise_table(x,restore(x,t))
        def hits(q,n,t):return x.hit[x.i,simulate(x,t,q,n)].sum(0)
        fixed=x.hit[x.i,c[2*x.v+x.paid,x.i]].sum(0)
        full=hits(aq,ar,t);old=hits(q,n,t)
        values.append([full-fixed,full-old,full-hits(an,ar,t),old-hits(now,n,t),hits(aq,ar,c)-fixed,hits(q,n,c)-fixed])
    out=np.stack(values)
    print(seed,(out.sum(2)>0).sum(0),out.sum((0,2)),flush=True)
if __name__=='__main__':
    for s in [1111,2222,3333,4444,5555]:stress(s)
