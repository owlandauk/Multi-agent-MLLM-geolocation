from exceptions13 import *
def precision(b,s):
    coords=np.where(s.ok[:,:,None],b.P,np.nan)
    results={}
    for power in [1,2,3,4,5]:
        y=coords*10**power
        exact=np.isclose(y,np.round(y),atol=1.e-6,rtol=0.)
        results[power]=exact.all(2)
    return results

def probe(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    one=precision(b,s)
    f=popularity(s.cc)
    print(ds)
    for p,r in one.items():
        x=r[i,k]&(k<6);y=r[:,:6].sum(1)>=4
        print(p,x.sum(),(b.hit[i,k]-b.med)[x].sum(0),y.sum(),(b.hit[i,k]-b.med)[y].sum(0))
    val=b.P[:,:6,:].copy()
    from collections import Counter
    freq=Counter(tuple(c) for c in val.reshape(-1,2))
    print(freq.most_common(5))
if __name__=='__main__':
    for ds in DEV:probe(ds)
