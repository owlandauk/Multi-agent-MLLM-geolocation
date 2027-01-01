from value22 import *
def option(b,p,now,n,bonus=.5,shrink=.5,kind='flat',unit=.2):
    # With a new low-confidence region the next query may undo a wrong move.
    # This additional value exists only after a new observation.
    prior=n[:,0]
    later=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,shrink,1.])
    later[:,7]+=bonus
    price=.5+.25*selector(b,p)['agree']
    if kind=='market':
        a=take(now,b.i>=0,b.tie,b.vlim)
        mass=np.where(a[:,None],p,np.eye(8)[0])
        lo,hi=0.,3.
        for _ in range(14):
            mid=(lo+hi)/2
            if (mass*(later>mid)).sum()>b.nlim:lo=mid
            else:hi=mid
        price=np.full(len(p),mid)
    # Discount V that produces a contradictory observation if it cannot be checked.
    penalty=0. if kind=='flat' else bonus*p[:,7]
    continuation=(p*np.maximum(later-price[:,None],0)).sum(1)-np.maximum(prior-price,0)
    today=now-unit*penalty
    return today+unit*continuation,today,np.column_stack([prior,later[b.i,obs(b)]])
def study(fn):
    rows=[]
    for ds in DEV:
        b=scoring(ds);p,u,_=forecast(ds);p=updated(b,p)
        q,now,n=route12(b,p,u)
        t=table21(ds)
        def val(q,n):
            return b.hit[b.i,simulate(b,t,q,n)]
        ref=val(q,n)
        result={}
        for key,(h,y,r) in fn(b,p,q,now,n).items():
            full=val(h,r)
            result[key]=np.r_[(full-ref).sum(0),(full-val(y,r)).sum(),(full-val(q,r)).sum(),(full-val(h,n)).sum()]
        rows.append(result)
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}
def grid(b,p,q,now,n):
    out={'start':(q,now,n)}
    for kind in ['flat','risk','market']:
        for boost in [.25,.5,.75]:
            for discount in [.5,1.]:
                out[kind,boost,discount]=option(b,p,now,n,boost,discount,kind)
    return out
if __name__=='__main__':
    for key,a in study(grid).items():
        print(key,a[:,:5].sum(1),a[:,5],a[:,6],a[-1,:5])
