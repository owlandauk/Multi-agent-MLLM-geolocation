from endpoints13 import *
def observations(s,sl=True,dst=True):
    # Only direct coordinates, direct G, and already purchased hierarchy V.
    i,D,a=s.i,s.D,s.a
    valid=s.ok[:,:8].copy()
    valid[:,7]&=s.spec[:,7]
    P=popularity(s.cc[:,:8])
    freq=P[i,a]
    spec=s.spec[:,:8]
    d=D[:,:8,:8]
    v=d[:,7,6]
    da=d[i,a,:]
    gap=da[:,6]
    direct=d[:,:6,:6]
    near=(da[:,:6]<=750).sum(1)
    far=(da[:,:6]<=2500).sum(1)
    common=near/6
    known=(s.text[:,:6]).mean(1)
    def soft(r):
        yes=1/(1+(da/r)**2)
        direct=opinion(yes[:,:6].sum(1),valid[:,:6].sum(1).clip(1),sl)
        other=opinion((yes[:,6:]*valid[:,6:]).sum(1),valid[:,6:].sum(1),sl)
        return combine(direct,other,dst),direct[0]*other[1]+direct[1]*other[0]
    x,y=soft(750);p,q=soft(2500)
    rho=(d[:,:6,6]<=750).sum(1)
    g=s.text[:,6]&s.spec[:,6]
    h=s.text[:,7]&s.spec[:,7]
    supported=(d[:,:6,7]<=750).sum(1)
    geographic=s.H[:,:8].max(1)
    h1=s.H[i,a]
    h2=s.H[:,6]
    draw=(d[:,:6,6]<=2500).sum(1)
    uncertainty=1.-abs(2*x-1)
    return dict(rare=1-freq,known=known,close=common,far=far/6,geo=g*1.,paid=s.v*1.,spec=h*1.,
                vmatch=(v<750)*1.,repeat=(v<25)*1.,vnear=(da[:,7]<=750)*1.,affinity=rho/6,diverse=draw/6,
                unsupported=(supported==0)*1.,prior=geographic,ha=h1,hg=h2,weak=s.conf[:,0],
                closeagree=x,broadagree=p,conflict=y,wide=q,entropy=uncertainty,
                cand=((d[:,:6,:6]<=750).sum(1).max(1))/6,risk=1-abs(2*p-1))
def sweep(ds):
    b,s,k,t=current(ds)
    i=b.i
    p,u,_=forecast(ds);_,_,n=route12(b,updated(b,p),u)
    prior=n[i,s.v.astype(int)]
    z=observations(s)
    out={}
    for tag,x in z.items():
        for step in [.1,.25,.5]:
            for sign in (-1,1):
                dest=take(prior+sign*step*x,i>=0,b.tie,b.nlim)
                r=2*s.v+dest
                out[(tag,sign,step)]=score(b,t[r,i],k)
    return out
if __name__=='__main__':
    data=[sweep(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=8 and v.sum(1).min()>=-1:print(k,v.ravel())
