from coarse39 import *
from places39 import *
def evalcity(fn,small=True):
    data=[]
    for j,(b,s,k,w,inputs,g,old,h,info) in enumerate(cases38(small)):
        pts,wt,match=read39(DEV[min(j,2)],b,s)
        extended=np.concatenate([h,(geo(pts,b.gt[:,None])[:,:,None]<=RADII)],1)
        choices=fn(b,s,k,w,inputs,g,old,pts,wt,match)
        base=h[s.i,old]
        data.append({key:(extended[s.i,v]-base).sum(0) for key,v in choices.items()})
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
def guess39(b,s,k,w,inputs,g,old,pts,wt,match):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    finish,m,f,mat,z,oldx=terms(s)
    dp=geo(np.where(valid[:,:,None],b.P,np.nan)[:,:,None],pts[:,None])
    dp=np.nan_to_num(dp,nan=1e6)
    active=s.v&~s.spec[:,7]&(wt.sum(1)>0)
    out={}
    for name,l in [('neighbor',dp<=200),('metro',dp<=25),('kernel',sum(1/(1+(dp/r)**2) for r in [200,750,2500]))]:
        for tag,weight in [('raw',wt),('shared',wt*match),('first',wt*np.array([1.,0.])),('alt',wt*np.array([0.,1.]))]:
            support=(l*weight[:,None]).sum(2)
            for power in [1.,2.,4.]:
                delta=support*power
                j=finish(f+delta,m+.5*delta)
                dist=D[i,j,k]
                scope=(dist>200)&(D[i,j,oldx]>200)&active
                for key,gate in [('all',i>=0),('near',dist<=2500),('far',dist>2500),
                                 ('anchor',k==6),('direct',k<6),('weak',~s.n)]:
                    out[name,tag,power,key]=np.where(scope&gate,j,old)
    return out
if __name__=='__main__':review39(evalcity(guess39))
