"""Reconsider whether a purchased reply justified leaving the no-query prediction."""
from collision47 import *
from check import combine
from final43 import coordinates
def guard(ds,s,x,old):
    r=s.r
    stop=coordinates(ds,np.zeros(len(r.i),int))
    gap=geo(old,stop)
    stopd=geo(stop[:,None],s.x)
    nowd=geo(old[:,None],s.x)
    # Vote change on hypotheses formed without access to the purchased result.
    direct=np.arange(s.x.shape[1])<=12
    paid=~direct
    w=s.weights
    def support(d):
        return np.stack([1/(1+(d/h)**4) for h in (25,200,750,2500)],2)
    diff=np.nan_to_num(support(nowd)-support(stopd))
    def margin(mask):
        mass=w[:,mask,None]
        return (diff[:,mask]*mass).sum(1)/(1+mass.sum(1))
    separate=margin(direct)
    add=margin(paid)
    cost=np.array([.25,.4,.25,.1])
    independent=(separate@cost)
    fresh=(add@cost)
    # A fallback or silent answer gives no license to reverse a regional prediction.
    purchase= (r.m>0)
    specific=r.s.spec[:,7]|r.s.spec[:,9:].any(1)
    two=(r.m==3)
    narrow=(gap>25)&(gap<=750)
    far=gap>750
    family=(w[:,paid]>0)&(nowd[:,paid]<=200)
    explicit=(family.sum(1)>0)
    protect=(gap>25)&purchase
    before=freq(ds,stop)
    after=freq(ds,old)
    veto={'fallback':~specific,'no_paid':~explicit,'reversal':(fresh<=0)&(independent<0),
          'weak':fresh+independent<0,'duplicate':(after>before)&(independent<0),
          'disagree':(independent<0)&(separate[:,1]<0)&(separate[:,2:]<=0).all(1),
          'two':two&(fresh+independent<0)}
    for k,v in veto.items():
        for name,band in [('mid',narrow),('far',far)]:
            yield k+'_'+name,protect&band&v,stop
def screen(ds):
    s,x,old=base(ds,solve(ds,plan(ds)))
    gates=list(guard(ds,s,x,old))
    d=hits(ds,gates[0][2])-hits(ds,old)
    print(ds,'all',d.sum(0),flush=True)
    return {k:np.r_[v.sum(),d[v].sum(0)] for k,v,_ in gates}
if __name__=='__main__':
    data=[screen(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,3],z[:,1:].sum(1),z[3,1:])
