"""Model a location report as a mixture of a localized reply and a background guess."""
from rings25 import *
from scipy.special import softmax
def background27(b,s,r):
    n=(s.D[:,:6,:6]<750).sum(2)
    raw=np.stack([s.ok[:,:6],n<=1,n<=2],2).astype(float)
    hist=maps(b,s,r,raw)
    return (hist+2)/(raw[s.ok[:,:6]].sum(0)+4)
def fit27(s,dist,base,rho,sl=True,dst=True):
    # For hypothesis i, observation j is either from the local component or
    # a geographically nonuniform background. Do not count self-agreement.
    valid=layers(s)[4]
    like=np.log1p(rho*dist/base[:,None])
    like*=~np.eye(14,dtype=bool)
    corr=(s.D<=25)&valid[:,None]
    family=(np.arange(14)<6)[:,None]==(np.arange(14)<6)[None]
    size=(corr&family).sum(2).clip(1)
    w=valid/np.sqrt(size)
    direct=(like[:,:,:6]*w[:,None,:6]).sum(2)
    other=(like[:,:,6:]*w[:,None,6:]).sum(2)
    # Discount contradictory clusters of replies, preserving uncertainty.
    def opinion27(e,count):
        rate=e/np.maximum(count,1)
        return opinion(rate*count,count,sl)
    logmax=np.log1p(rho/base)
    a=opinion27(direct,(w[:,:6]*logmax[:,:6]).sum(1,keepdims=True))
    b=opinion27(other,(w[:,6:]*logmax[:,6:]).sum(1,keepdims=True))
    fused=combine(a,b,dst)
    return direct+other,fused
def scan(b,s,k):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    out={}
    for radius in (200,750):
        kernel=np.exp(-.5*(D/radius)**2)
        bg=background27(b,s,radius)
        for channel in (0,1):
            for rho in [.05,.5]:
                raw,fused=fit27(s,kernel,bg[:,:,channel],rho)
                for tag,score in [('raw',raw),('fused',fused*20)]:
                    j=np.where(valid,score,-1e9).argmax(1)
                    gain=score[i,j]-score[i,k]
                    gap=D[i,j,k]
                    safe=~((D[i,k]<=2500)&(D[i,j]>2500)&valid).any(1)
                    strong=s.spec[:,7]&(D[i,k,7]<=200)
                    better=(D[i,j,:6]<=200).sum(1)>(D[i,k,:6]<=200).sum(1)
                    for key,m in [('direct',k<6),('g',k==6),('weak',~strong),('support',better)]:
                        for tier,use in [('regional',safe&(gap<=2500)),('far',gap>2500)]:
                            out[radius,channel,rho,tag,key,tier]=np.where((gap>200)&(gain>2)&m&use,j,k)
    return out
if __name__=='__main__':
    y=screen25(scan)
    for k,v in sorted(y.items(),key=lambda z:-z[1][:,2].sum())[:5]:print(k,v[:2].sum(0),v[2:].sum(0))
