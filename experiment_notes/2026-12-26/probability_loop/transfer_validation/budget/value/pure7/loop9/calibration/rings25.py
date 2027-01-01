from headroom25 import *
from duplicate17 import quality
def inputs25(ds):
    src=cohort7(ds)
    b,s,k,_,_=current24(ds)
    return src,s,np.where(k>=14,k-14,k)
def screen25(fun):
    data=[]
    for ds in DEV:
        b,s,k=inputs25(ds)
        data.append(quality(ds,fun(b,s,k),b,s,k))
    y={key:np.concatenate([d[key] for d in data]) for key in data[0]}
    def stats(x):
        a=np.vstack([x[:2],x[2:].sum(0)])
        return (a.sum(1).min()>=-1,a[:,4].min()>=-1,a[:,2].min()>=0,a[:,2].sum(),a.sum())
    for k,v in sorted(y.items(),key=lambda z:stats(z[1]),reverse=True)[:6]: print(k,v[:2].sum(1),v[2:].sum(0),int((v[2:,2]>0).sum()))
    for k,v in sorted(y.items(),key=lambda z:-z[1].sum())[:4]: print(k,v[:2].sum(1),v[2:].sum(0))
    return y
def directions(b,s,r):
    d=s.D[:,:6,:6]
    vote=np.stack([((d<=t)&~np.eye(6,dtype=bool)).sum(2) for t in (25,200,750,2500,20030)],2)
    raw=np.concatenate([vote/5,1.*(vote>=2),1.*(vote>=1)],2)
    hist=maps(b,s,r,raw)
    counts=raw[s.ok[:,:6]].sum(0)
    for i,j in [(0,1),(1,2),(2,3),(3,4),(1,3)]:
        for mode,offset in [('vote',0),('two',5),('one',10)]:
            p=counts[i+offset]/counts[j+offset]
            field=(hist[:,:,i+offset]-p*hist[:,:,j+offset])/(hist[:,:,j+offset]+15)
            yield (i,j,mode),field
def scan(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D=s.i,s.D
    out={}
    for r in [200,750]:
        for tag,w in directions(b,s,r):
            delta=(mat*np.expm1(w[:,None])).sum(2)
            j=finish(f+delta,m+.5*delta)
            gap=D[i,k,j]
            ok=(gap>200)&(D[i,old,j]>200)
            for label,valid in [('far',gap>2500),('mid',(gap<=2500)&~s.spec[:,7]),('local',(gap<=2500)&~(s.spec[:,7]&(D[i,k,7]<200)))]:
                out[r,tag,label]=np.where(ok&valid,j,k)
    return out
if __name__=='__main__':screen25(scan)
