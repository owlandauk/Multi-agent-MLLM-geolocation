from locked32 import *
from potential32 import compact32
from duplicate17 import quality
from rare28 import votes28
from distant29 import show29
from batches26 import batches
def env33():
    for idx,(b,x,t,p,q,now,n,simple,h) in enumerate(compact32()):
        mask=routes(b,q+.2*np.minimum(x[:,7]-x[:,4],0),n)
        yield idx,b,visible(b,mask>=2,mask%2==1),t[mask,b.i],t,h,mask
def assay33(fn,small=True):
    data=[]
    coll=batches() if small else None
    for j,b,s,actual,t,h,m in env33():
        if j>=3 and not small:break
        if j<3:
            ds=DEV[j]
            names=geoinfo(ds).named
            inputs=lookup15(ds,b)
        else:
            bb,idx,inputs,*_=next(coll)
            assert np.array_equal(bb.tie,b.tie)
            names=geoinfo('original').named[idx]
        k=np.where(actual>=14,actual-14,actual)
        ix=np.tile(np.arange(14),(len(b.i),1))
        for col in range(6):ix[:,col]=refine(b,s,b.i*0+col,inputs)
        assert np.array_equal(ix[b.i,k],actual)
        base=h[b.i,actual]
        results=fn(b,s,k,names)
        data.append({key:(h[b.i,ix[b.i,v]]-base).sum(0) for key,v in results.items()})
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
def summary33(y):
    def stats(x):
        total=x[:3].sum(1)
        small=x[3:,[2,4]].sum(1)
        return (int(total.min()>=-1),int(x[:3,2].min()>=-1),int(x[:3,4].min()>=-1),int((small>0).sum()-(small<0).sum()),int(small.sum()))
    for k,v in sorted(y.items(),key=lambda z:stats(z[1]),reverse=True)[:6]:
        print(k,stats(v)[3:],v[:2].sum(1),v[2],v[3:].sum(0))
    for k,v in sorted(y.items(),key=lambda z:-z[1][2,[2,4]].sum())[:3]:print(k,v[:2].sum(1),v[2])
def headroom():
 for j,b,s,actual,t,h,m in env33():
    if j>=3:break
    valid=layers(s)[4]
    print(j)
    for r in [2,4]:
        good=h[b.i,actual,r]
        paid=(h[:,:14,r]*valid)>0
        alternatives=~good.astype(bool)&paid.any(1)
        print(r,alternatives.sum(),(alternatives&s.n).sum(),paid[alternatives].sum(0),'names',paid[alternatives,9:].any(1).sum())
if __name__=='__main__':headroom()
