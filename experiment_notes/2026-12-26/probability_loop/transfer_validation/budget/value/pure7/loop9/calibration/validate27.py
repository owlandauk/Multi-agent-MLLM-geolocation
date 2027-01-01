from distant27 import *
from batches26 import batches
def validate():
    allrows=[]
    for b,idx,inputs,base,t,p,u in batches():
        q,_,n=route22(b,p,u)
        m=routes(b,q,n)
        i=b.i;s=visible(b,m>=2,m%2==1)
        k=base[m,i]
        a=distant(b,s,k)
        h=np.concatenate([b.hit,(geo(inputs[1][:,:6],b.gt[:,None])[:,:,None]<=RADII)],1)
        old=h[i,t[m,i]]
        rows={}
        for key,j in a.items():
            if key[0]!='fused' or key[2]!=2.:continue
            val=h[i,refine(b,s,j,inputs)]-old
            rows[key]=np.r_[(j!=k).sum(),val.sum(0)]
        allrows.append(rows)
    for k in allrows[0]:
        v=np.stack([r[k] for r in allrows])
        print(k,v.sum(0),int((v[:,1:].sum(1)>0).sum()),int((v[:,1:].sum(1)<0).sum()))
if __name__=='__main__':validate()
