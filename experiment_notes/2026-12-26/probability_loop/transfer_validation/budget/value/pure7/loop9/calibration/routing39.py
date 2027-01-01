from contrast39 import *
from option29 import price29
def scenarios39():
    for idx,((b,x,t,p,q,now,n,simple,h),(_,s,k,w,inputs,g,old,y,_)) in enumerate(zip(compact32(),cases38())):
        shift=.2*(x[:,7]-x[:,4])*(1-selector(b,p)['agree'])
        ds=DEV[min(idx,2)]
        off=np.zeros_like(b.i,bool)
        pts,wt,match=read39(ds,b,visible(b,~off,off))
        t37=t.copy()
        for a in range(4):
            view0=visible(b,np.full(len(b.i),bool(a//2)),np.full(len(b.i),bool(a%2)))
            t37[a]=correct37(b,view0,t[a],inputs,g)
        assert np.array_equal(old,simulate(b,t37,q+shift,n))
        yield b,t37,p,q+shift,now+shift,n,simple,y,pts,wt,match
def signals39(b,pts,wt,match):
    # For hypothesis generation only on the V branch; the unseen branch is constant.
    i,a=b.i,b.a
    d=geo(b.P[:,:7,None],pts[:,None])
    close=d<750
    med=close[i,a]
    anchor=close[:,6]
    cover=close[:,:6].any(1)
    first=wt[:,0]>0
    pair=geo(pts[:,0],pts[:,1])<=750
    return dict(med=med[:,0],anchor=anchor[:,0],either=med[:,0]|anchor[:,0],
                any=cover[:,0],both=med[:,0]&anchor[:,0],competing=(med&~anchor).any(1)&(anchor&~med).any(1),
                alternative=(cover&~med&~anchor)[:,0],novel=first&~cover[:,0]&~anchor[:,0],
                known=first,consensus=pair,split=(wt>0).all(1)&~pair,primary=first&(match[:,0]>.5))
def conditional39(b,p,flag):
    pilot=first_wave(b)&(obs(b)==0)
    context=pre(b)
    # posterior predictive Pr(event | coarse V, observed initial evidence)
    rate=(flag[pilot].sum()+1)/(pilot.sum()+2)
    for idx in (0,1):
        col=context[:,idx]
        count=np.bincount(col[pilot],minlength=col.max()+1)[col]
        hit=np.bincount(col[pilot],weights=flag[pilot],minlength=col.max()+1)[col]
        rate=(hit+16*rate)/(count+16)
    return rate
def modified39(b,p,q,now,n,flag,prob,gain,cost,width):
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    skip=n[:,0]
    change=option(skip*(1+gain)-cost)-option(skip-cost)
    ranks=n.copy()
    ranks[:,1]*=1+gain*(flag&(obs(b)==0))
    return q+.2*p[:,0]*prob*change,now,ranks
def routes39(b,p,q,now,n,pts,wt,match):
    cost,width=price29(b,p)
    for tag,flag in signals39(b,pts,wt,match).items():
        prob=conditional39(b,p,flag)
        for gain in [-.125,-.25,.125,.25]:
            yield (tag,gain),*modified39(b,p,q,now,n,flag,prob,gain,cost,width)
def test39(fn):
    rows=[]
    for b,t,p,q,now,n,simple,h,pts,wt,match in scenarios39():
        def val(key,price):
            return h[b.i,simulate(b,t,key,price)].sum(0)
        ref=val(simple,n);old=val(q,n)
        data={}
        for key,z,y,r in fn(b,p,q,now,n,pts,wt,match):
            value=val(z,r)
            data[key]=np.r_[value-ref,(value-val(y,r)).sum(),value-old]
        rows.append(data)
    scores={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    def stats(x):
        main=x[:3,:5].sum(1); small=x[3:,:5].sum(1)
        return (int(min(main.min(),x[:3,5].min())>0),int(min(x[:3,6:].sum(1).min(),0)),int(min(x[2,6:].sum(),x[3:,6:].sum())),int(small.sum()),int((x[3:,5]>0).sum()))
    for k,v in sorted(scores.items(),key=lambda z:stats(z[1]),reverse=True)[:8]:
        print(k,stats(v),v[:3,6:].sum(1),v[:3,5],v[2,6:],v[3:,6:].sum(0))
    return scores
if __name__=='__main__':test39(routes39)
