from distinct28 import *
from batches26 import batches
def validate28(fn=distinct28):
    data=[]
    for b,idx,inputs,base,t,p,u in batches():
        q,_,n=route22(b,p,u)
        m=routes(b,q,n);i=b.i;s=visible(b,m>=2,m%2==1)
        k=base[m,i]
        info=SimpleNamespace(named=geoinfo('original').named[idx])
        proposals=fn(b,s,k,inputs,info)
        h=np.concatenate([b.hit,(geo(inputs[1][:,:6],b.gt[:,None])[:,:,None]<=RADII)],1)
        old=h[i,t[m,i]]
        snap=np.tile(np.arange(14),(len(i),1))
        for col in range(6):snap[:,col]=refine(b,s,i*0+col,inputs)
        assert np.array_equal(snap[i,k],t[m,i])
        data.append({key:np.r_[np.sum(j!=k),(h[i,snap[i,j]]-old).sum(0)] for key,j in proposals.items()})
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
if __name__=='__main__':
    y=validate28()
    for k,v in y.items():
        if k[1]=='V':
            print(k,v.sum(0),int((v[:,3]>0).sum()),int((v[:,3]<0).sum()))
