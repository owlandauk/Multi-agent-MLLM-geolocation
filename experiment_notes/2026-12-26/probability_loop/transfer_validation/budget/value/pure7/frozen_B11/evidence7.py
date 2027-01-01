"""Location scoring on a masked 7B response view. No access to evaluation arrays."""
import numpy as np

def popularity(cc):
    # Input-batch statistic computed solely from the six direct draws and G.
    h=np.bincount(cc[:,:7].ravel(),minlength=int(cc.max())+1).astype(float)
    h[0]=0
    return h[cc]/max(h.sum(),1)

def opinion(z,n,sl):
    # Subjective binary opinion with two units of prior strength. Missing
    # channels are vacuous even when finite-sample shrinkage is ablated.
    w=2 if sl else 0
    denom=np.maximum(n+w,1.e-10)
    b,d=z/denom,(n-z)/denom
    return b,d,1-b-d

def combine(left,right,dst,rate=.5):
    b,d,u=left
    c,e,v=right
    if dst:
        # Yager combination: all contradictory mass goes to ignorance.
        unknown=u*v+b*e+d*c
        return b*c+b*v+u*c+rate*unknown
    active=(u<1-1.e-8).astype(float)+(v<1-1.e-8)
    return rate+(b-rate*(1-u)+c-rate*(1-v))/np.maximum(1,active)

def layers(s):
    D=s.D
    ok=s.ok.copy()
    ok[:,7]&=s.spec[:,7]
    fine=s.spec.copy()
    fine[:,:6]=True
    fine&=ok
    freq=popularity(s.cc)
    w=ok*(1-freq)
    # Country-only coordinates have no local precision.
    m,l,h=[1/(1+(D/r)**2) for r in (200,750,2500)]
    src=fine[:,None]*(m+l)
    local=(src*w[:,None]).sum(2)
    region=(w[:,None]*h).sum(2)
    exact=(w[:,None]*(D<=2500)).sum(2)
    country=((D<=2500)*s.H[:,None]).max(2)
    return local,region,exact,country,fine,w,src,h

def estimates(s,feats,sl,dst):
    local,h,ex,country,fine,w,src,reg=feats
    def support(kernel):
        def op(ids):
            good=w[:,ids]
            return opinion((kernel[:,:,ids]*good[:,None]).sum(2),good.sum(1,keepdims=True),sl)
        return combine(op(slice(0,6)),op(slice(6,None)),dst)
    return support(src*.5),support(reg),support(s.D<=2500)

def resolve(s,z,mid,far,cut=1.,radius=750,restore=True,local=False):
    i,D,k=s.i,s.D,s.k
    fine=z[4]
    ex=z[2]
    near=np.where(fine,mid,-1.e8).argmax(1)
    remote=np.where(fine,far,-1.e8).argmax(1)
    possible=(D[i,k,near]>radius)&(D[i,k,near]<=2500)&(ex[i,k]-ex[i,near]<=cut)
    picked=np.where((D[i,k,remote]>2500)&fine[i,remote],remote,
            np.where(possible&fine[i,near],near,k))
    if local:
        # Permit a regional point to move to a better-supported city.
        score=((D<=200)*fine[:,None]).sum(2)
        cand=np.where(fine,score+.2*z[0]+.3*s.spec,-1.e8).argmax(1)
        good=(D[i,cand,picked]>200)&(D[i,cand,picked]<=750)&(~s.spec[i,picked])
        picked=np.where(good&(score[i,cand]>score[i,picked]),cand,picked)
    if not restore:return picked
    result=picked.copy()
    for j in (6,7):
        good=s.spec[:,j]&(D[i,picked,j]<=200)&(picked!=k)
        if j==6:good&=result!=7
        result=np.where(good,j,result)
    return result
