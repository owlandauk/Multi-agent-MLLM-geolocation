from prior import *
from extras import extra

def view(b,v=None,n=None):
    s=observe(b,v,n)
    s.H=b.H*s.ok*s.v[:,None]
    return s

def gains(f,ds=DEV):
    runs=[]
    for name in ds:
        b=extra(read(name),name)
        runs.append({k:delta(b,p) for k,p in f(view(b)).items()})
    return {k:np.stack([r[k] for r in runs]) for k in runs[0]}

def midfar(s,m,f,base=None,threshold=750):
    i,D,a=s.i,s.D,s.a
    k=s.k if base is None else base
    far=selector(s,f,0,2500,base=k)
    near=selector(s,m,0,threshold,base=k)
    return np.where(far!=k,far,np.where(D[i,near,k]<=2500,near,k))

def test(s):
    ok,fine,eq=features(s)
    i,D,a,k=s.i,s.D,s.a,s.k
    prob=prop(s)
    f,m,l,h=[1/(1+(D/r)**2) for r in (25,200,750,2500)]
    y={}
    for weight in [1.]:
        wr=ok*(1-prob)**weight
        a1=fine[:,None]
        mid=(wr[:,None]*(a1*(m+l)+h)).sum(2)
        far=(wr[:,None]*(a1*(m+l)+2*h)).sum(2)
        H=s.H
        conf=(H.max(1)>0)
        limited=np.where(s.spec[:,7,None],0.,H)
        for tag,z in [('none',H*0),('prob',H),('limited',limited),
                ('log',np.log(.2+H)),('broad',((D<=2500)*(H[:,None,:])).max(2)),
                ('near',((D<=750)*(H[:,None,:])).max(2))]:
            for power in ([0] if tag=='none' else [1,2,4,8]):
                y[tag+str(power)]=midfar(s,np.where(fine,mid+power*z,-1.e8),np.where(fine,far+power*z,-1.e8))
    return y
if __name__=='__main__':disp(gains(test))
