"""Model whether the V observation changes the terminal, conditional on its type."""
from latent30 import expand30,price29
from potential32 import *

def events34(b,t):
    # Evaluate only in the V branch; N-response arms never enter this transition.
    x,y=t[0],t[2]
    x=np.where(x>=14,x-14,x);y=np.where(y>=14,y-14,y)
    i=b.i;D=b.D
    gap=D[i,x,y]
    direct=D[i,x,:6];new=D[i,y,:6]
    gain=sum((new<=r).mean(1)-(direct<=r).mean(1) for r in (200,750,2500))
    city=b.spec[:,7]&b.text[:,7]
    near=city&(D[i,y,7]<200)
    return dict(local=gap>200,broad=gap>2500, loss=(gap>200)&(gain<0),
                resolve=(gap>200)&(gain>=0),unconfirmed=(gap>200)&~near,
                away=(gap>200)&near, validate=(gap<=200)&near,echo=(gap<=200)&city,
                risky=(gap>2500)&(gain<0), endorsed=(gap>200)&(b.H[i,y]>b.H[i,x]))
def branch34(b,p,now,n,event,prob,gain,price,width):
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    skip=n[:,0]
    later=skip[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    # Concave saturation from the remaining fraction of the N request.
    changed=later*(1.+gain)
    continuation=(prob[:,:8]*option(later-price[:,None])+prob[:,8:]*option(changed-price[:,None])).sum(1)-option(skip-price)
    rank=np.column_stack([skip,n[:,1]*(1+gain*event)])
    return now+.2*continuation,now,rank
def screen34():
    rows=[]
    for b,x,t,p,q,now,n,simple,h in compact32():
        delta=.2*np.minimum(x[:,7]-x[:,4],0.)
        q=q+delta;now=now+delta
        price,width=price29(b,p)
        def val(key,price):
            return h[b.i,simulate(b,t,key,price)].sum(0)
        ref=val(simple,n);old=val(q,n)
        data={}
        for key,event in events34(b,t).items():
            prob=expand30(b,p,event)
            for gain in [.125,-.125,.25,-.25]:
                z,y,r=branch34(b,p,now,n,event,prob,gain,price,width)
                value=val(z,r)
                data[key,gain]=np.r_[value-ref,(value-val(y,r)).sum(),value-old]
        rows.append(data)
    scores={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    def stats(x):
        main=x[:3,:5].sum(1); small=x[3:,:5].sum(1)
        return (int(min(main.min(),x[:3,5].min())>0),int((small>0).sum()-(small<0).sum()),int(small.sum()),int((x[3:,5]>0).sum()))
    for k,v in sorted(scores.items(),key=lambda z:stats(z[1]),reverse=True)[:9]:
        print(k,stats(v),v[:3,6:].sum(1),v[:3,5],v[2,6:],v[3:,6:].sum(0))
    return scores
if __name__=='__main__':screen34()
