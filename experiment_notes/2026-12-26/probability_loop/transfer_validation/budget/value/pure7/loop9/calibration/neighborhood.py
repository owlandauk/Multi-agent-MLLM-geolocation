from locked21 import *
@lru_cache(maxsize=3)
def input21(name):
    b,s,x=input19(name)
    return b,s,smooth21(b,s,x)
def assay21(fn):
    results=[]
    for ds in DEV:
        b,s,k=input21(ds)
        results.append(quality(ds,fn(b,s,k),b,s,k))
    y={key:np.concatenate([r[key] for r in results]) for key in results[0]}
    def summary(v):
        main=np.vstack([v[:2],v[2:].sum(0)])
        return (int(main.sum(1).min()),int(main[:,2].min()),int(main[:,4].min()),int((v[2:,2]>0).sum()),int(main[:,2].sum()))
    ranked=sorted(y.items(),key=lambda item:(summary(item[1])[1]>=0,summary(item[1])[2]>=-1,summary(item[1])[0]>=-2,summary(item[1])[4]),reverse=True)
    for key,v in ranked[:8]:print(key,summary(v),v[:2].sum(1),v[2:].sum(0))
    return y
def anchors(b,s,k):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    observed=z=layers(s)
    full=z[4]
    prior=contrasts(b,s,200)
    w=ok*(1-popularity(s.cc))
    d=D[i,k]
    out={}
    for tag in ['residual','outlier','specific','verify','diffuse']:
        for sign in [1,-1]:
            trust=w*np.exp(sign*prior[tag])
            support=sum((trust[:,None]/(1+(D/r)**2)).sum(2) for r in (200,750,2500))
            for radius in (200,750):
                valid=full&(d<=radius)
                j=np.where(valid,support,-1e8).argmax(1)
                shifted=D[i,k,j]
                move=shifted>25
                for key,m in [('direct',k<6),('weak',~s.text[i,k]),('hier',k==7),('name',k>=9),('g',k==6)]:
                    out[(tag,sign,radius,key)]=np.where(move&m&valid[i,j],j,k)
    return out
if __name__=='__main__':assay21(anchors)
