"""Simultaneous controls: C11 and the revised terminal policy observe the same queries."""
from scenarios14 import *
from groups12 import slice12
def twocases():
    for name,b,p,u,t in cases():
        if name in DEV[:2]:
            with np.load(F13/name/'arms.npz') as z:c=z['tC11']
        else:
            c=np.stack([decide(visible(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool))) for v,n in product([False,True],repeat=2)])
        assert np.array_equal(c[2*b.v+b.paid,b.i],decide(visible(b)))
        yield name,b,p,u,t,c

def evaluate16(gen):
    res=[]
    for name,b,p,u,t,c in twocases():
        i=b.i
        def value(y,r):return b.hit[i,y[r,i]].sum(0)
        fixed=2*b.v+b.paid
        q,now,n=route12(b,p,u)
        original=routes(b,q,n)
        origin=value(t,original)
        baseline=value(c,fixed)
        table={}
        for tag,(h,g,x) in gen(b,p,u,q,now,n).items():
            m=routes(b,h,x)
            ref=routes(b,g,x)
            full=value(t,m)
            table[tag]=np.r_[(value(c,m)-baseline).sum(),(full-value(t,ref)).sum(),(full-origin).sum(),(full-value(t,fixed)).sum(),full[-1]-origin[-1]]
        res.append(table)
    return {k:np.stack([r[k] for r in res]) for k in res[0]}
def summary16(y):
    table=[]
    for k,m in y.items():
        small=m[3:];main=m[:3]
        if (main[:,0]<0).any() or (main[:,1]<0).any() or main[:,2].min()<-5:continue
        wins=(small>0).sum(0)
        table.append((wins[:2].sum(),small[:,0].sum(),str(k),main[:,:3].ravel(),wins[:2],small.sum(0)))
    for row in sorted(table,key=lambda t:t[:2],reverse=True)[:8]:print(*row)
    print('baseline',y['base'][:3],y['base'][3:].sum(0))

def variants(b,p,u,q,now,n):
    out={'base':(q,now,n)}
    z=obs(b)
    prior=n[:,0]
    price=.5+.25*selector(b,p)['agree']
    initial=immediate(b,True,True)+first_wave(b)*5
    for new in [1.,.75,1.25]:
        for fallback in [1.,.75,1.25]:
            for same in [.25,.5,.75]:
                weight=np.array([fallback,1.,.25,same,same,new,new,1.])
                later=prior[:,None]*weight
                cont=(p*np.maximum(later-price[:,None],0)).sum(1)-np.maximum(prior-price,0)
                ranks=np.column_stack([prior,later[b.i,z]])
                for shrink in [0.,.5,1.]:
                    today=now+shrink*(initial-now)
                    out[(new,fallback,same,shrink)]=today+.2*cont,today,ranks
    return out
if __name__=='__main__':summary16(evaluate16(variants))
