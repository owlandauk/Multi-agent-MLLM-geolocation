"""Estimate action risk by integrating over the response probability given initial agreement."""
from residual35 import *
def controls(b,p,q,now,n,t,x):
    delta=.2*np.minimum(x[:,7]-x[:,4],0.)
    q=q+delta;now=now+delta
    pilot=first_wave(b)
    yield 'current',q,now,n
    for name,y in events34(b,t).items():
        prob=expand30(b,p,y)
        mass=prob[:,8:].sum(1)
        shift=mass-y[pilot].mean()
        for scale in [.1,-.1]:
            for tag,w in [('local',shift),('risk',np.maximum(shift,0)),('novel',(prob[:,13:]).sum(1))]:
                adj=scale*w
                yield (name,tag,scale),q+adj,now+adj,n
def screen35(fn):
    rows=[]
    for b,x,t,p,q,now,n,simple,h in compact32():
        def val(key,price):
            return h[b.i,simulate(b,t,key,price)].sum(0)
        ref=val(simple,n);old=val(q+.2*np.minimum(x[:,7]-x[:,4],0.),n)
        data={}
        for key,z,y,r in fn(b,p,q,now,n,t,x):
            value=val(z,r)
            data[key]=np.r_[value-ref,(value-val(y,r)).sum(),value-old]
        rows.append(data)
    scores={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    def stats(x):
        main=x[:3,:5].sum(1); small=x[3:,:5].sum(1)
        return (int(min(main.min(),x[:3,5].min())>0),int(min(x[:3,6:].sum(1).min(),0)),int((small>0).sum()-(small<0).sum()),int(small.sum()),int((x[3:,5]>0).sum()))
    for k,v in sorted(scores.items(),key=lambda z:stats(z[1]),reverse=True)[:9]:
        print(k,stats(v),v[:3,6:].sum(1),v[:3,5],v[2,6:],v[3:,6:].sum(0))
    return scores
if __name__=='__main__':screen35(controls)
