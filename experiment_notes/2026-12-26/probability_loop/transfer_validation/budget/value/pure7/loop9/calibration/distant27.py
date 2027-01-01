from clutter27 import *
def distant(b,s,k):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    bg=background27(b,s,750)
    out={}
    def evid(r):return ((D<=r)&valid[:,None]).sum(2)
    for channel,rho,method in [(0,.05,'raw'),(1,.5,'fused')]:
        raw,fused=fit27(s,np.exp(-.5*(D/750)**2),bg[:,:,channel],rho)
        score=raw if method=='raw' else 20*fused
        j=np.where(valid,score,-1e9).argmax(1)
        gain=score[i,j]-score[i,k]
        gap=D[i,j,k]
        scope=(gap>2500)&(k==6)
        net=evid(2500)[i,j]-evid(2500)[i,k]
        g=s.H[i,j]-s.H[i,k]
        route=s.spec[:,7]&(D[i,j,7]<=200)
        for tag,w in [('any',i>=0),('more',net>0),('broad',net>=0),('country',g>=0),('agree',g>0),('rare',~s.spec[:,7]),('verify',route),('consensus',D[i,j,a]<=750),('weak',D[i,k,7]>750)]:
            for cut in [1.,2.,3.]:
                use=scope&w&(gain>cut)
                out[method,tag,cut]=np.where(use,np.where(route,7,j),k)
    return out
if __name__=='__main__':screen25(distant)
