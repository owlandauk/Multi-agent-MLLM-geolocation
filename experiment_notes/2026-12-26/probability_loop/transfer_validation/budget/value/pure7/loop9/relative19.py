from duplicate17 import *
from locked17 import corroborate17
def propensity(s,c,channel,alpha):
    # All inputs in this prior precede optional calls. Equal total weight
    # per image and leave out the current image's contribution for each source.
    _,code=np.unique(c,return_inverse=True)
    code=code.reshape(c.shape)
    eq=(code[:,:,None]==code[:,None,:7])&s.ok[:,None,:7]
    h=s.ok[:,:7].astype(float)
    if channel=='named':h*=s.text[:,:7]
    if channel=='precise':h[:,6]*=s.spec[:,6]
    if channel=='city':h[:,6]*=s.spec[:,6]&s.text[:,6]
    def count(w):
        f=np.bincount(code[:,:7].ravel(),weights=(w*h).ravel(),minlength=int(code.max())+1)
        return f[code]-(eq*(w*h)[:,None]).sum(2)
    greedy=count(np.array([1.,0,0,0,0,0,0]))
    sampled=count(np.array([0,.2,.2,.2,.2,.2,0]))
    geocode=count(np.array([0,0,0,0,0,0,1.]))
    if channel=='g':return (sampled-greedy)/(sampled+greedy+alpha)
    if channel=='cross':return (geocode-greedy)/(geocode+greedy+alpha)
    return (geocode-sampled)/(geocode+sampled+alpha)
def run(name):
    b,s,oldk,t=development(name)
    info=geoinfo(name)
    k=corroborate17(s,oldk,info.named)
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,old=terms(s)
    out={}
    for tag,c in [('geo',s.cc),('text',np.where(s.ok,info.named,'')),('local',prior9(b,s,100)),('wide',prior9(b,s,750))]:
        for label in ('direct','precise','named','g','cross'):
            w=propensity(s,c,label,5)
            if tag=='text':w*=c!=''
            for power in [.5,-.5]:
                delta=(mat*np.expm1(power*w[:,None])).sum(2)
                end=finish(f+delta,m+.5*delta)
                for tier,band in [('far',D[i,k,end]>2500),('near',(D[i,k,end]>200)&(D[i,k,end]<=2500))]:
                    use=band&(D[i,old,end]>200)
                    out[tag,label,power,tier]=np.where(use,end,k)
    return quality(name,out,b,s,k)
if __name__=='__main__':inspect(run)
