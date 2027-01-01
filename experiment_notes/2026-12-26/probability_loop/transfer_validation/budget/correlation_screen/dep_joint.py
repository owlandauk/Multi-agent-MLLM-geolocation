from dep_explore import *
from dep_first import first
def tables(b):
    h=b.hit;i=b.i
    oldidx=revised(b)
    idx=oldidx.copy()
    rank=[]
    for j in (0,1):
        v=np.full(len(i),j,bool)
        rank.append(rankers(b,v))
        for t in (0,1):
            x=np.full(len(i),t,bool)
            m=j*2+t
            idx[m]=regional(visible(b.D,v,x),idx[m],b.city,v&b.specific)
    return h[i,idx],{k:np.column_stack([r[k] for r in rank]) for k in rank[0]},h[i,oldidx]
def decide(b,q,r):
    v=pick(b,q,np.ones(len(b.i),bool),b.vquota)
    def take(z,m,n):
        return pick(b,z[b.i,v.astype(int)],m,n)
    el=b.eligible[b.i,v.astype(int)]
    pool=take(b.prior,el,min(int(b.xquota),el.sum()))
    x=take(r,pool,b.limit)
    return 2*v+x

def explore(b):
    h,r,_=tables(b)
    i=b.i
    q=first(b.D[:,:7,:7],b.a,b.city,b.q)
    def on(v,k):
        idx=decide(b,v,r[k])
        return (h[idx,i]-b.med).sum(0)
    out={k:on(b.q,k) for k in ('gain_inactive','neutral','consensus','agreement')}
    for key,v in q.items():out[key]=on(v,'consensus')
    return out

if __name__=='__main__':
    s=compare(explore)
    z,k=order(s,'consensus')
    show(z,k[:10]+['gain_inactive','neutral','ev1.0','look1.0'])
