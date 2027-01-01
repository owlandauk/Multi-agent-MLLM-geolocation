"""Measure how much one observed response influences the geographic decision."""
from locked19 import *
from duplicate17 import development,quality,inspect
from copy import deepcopy
@lru_cache(maxsize=3)
def input19(ds):
    b,s,x,t=development(ds)
    names=geoinfo(ds).named
    k=lexical(s,corroborate17(s,x,names),names)
    return b,s,k
def omit(s,l):
    x=deepcopy(s)
    x.ok[:,l]=False;x.cc[:,l]=0;x.spec[:,l]=False;x.H[:,l]=0;x.text[:,l]=False
    x.D[:,l,:]=x.D[:,:,l]=1.e6
    v=x.ok[:,:6]
    c=x.D[:,:6,:6].clip(0,20000)
    x.a=np.where(v,c.sum(2),np.inf).argmin(1)
    i=x.i
    j=np.where(x.spec[:,6]&(x.D[i,x.a,6]<500),6,x.a)
    center=np.where(x.spec[:,7]&(x.D[i,x.a,7]<200),7,j)
    x.k=np.where((s.k==s.a)|(s.k==l),center,s.k)
    return x
def replies(b,s):
    choices=[]
    for l in [0,1,2,3,4,5,6,9,10,11,12,13]:
        x=omit(s,l)
        k=final(b,x)
        choices.append(k)
    return np.stack(choices,1)
def consensus(s,k,choices):
    i,D,a=s.i,s.D,s.a
    valid=s.ok.copy();valid[:,7]&=s.spec[:,7]
    near=D[i[:,None],choices]
    out={}
    for mode,c in [('all',near),('direct',near[:,:6]),('geo',near[:,6:])]:
        for r in [200,750,2500]:
            count=(c<=r).sum(1)
            smooth=(1/(1+(c/r)**2)).sum(1)
            score=count+smooth/30+.01*s.spec
            top=np.where(valid,score,-1e8).argmax(1)
            gap=D[i,k,top]
            for label,mask in [('mid',(gap>200)&(gap<=2500)),('far',gap>2500)]:
                for cut in [.5,.8,1.]:
                    use=mask&(count[i,top]>=cut*c.shape[1])&(count[i,k]<.5*c.shape[1])
                    out[(mode,r,label,cut)]=np.where(use,top,k)
    return out
def trial(ds):
    b,s,k=input19(ds)
    choices=replies(b,s)
    np.savez(DATA/(ds+'_jack.npz'),choices=choices,tie=b.tie)
    return quality(ds,consensus(s,k,choices),b,s,k)
if __name__=='__main__':inspect(trial)
