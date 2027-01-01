"""Trust a claimed town over unsupported coordinates in an isolated area."""
from domain50 import *
from check import combine
def location_options(s,old):
    r=s.r
    rdist=geo(r.x[:,:6],old[:,None])
    raw=rdist<=1
    named=raw&r.s.text[:,:6]
    loc=distance(old)
    paired=geo(r.x[:,:6],r.lex[:,:6])
    evidence=geo(r.x,old[:,None])
    suspect=named&(paired>25)
    foreign=named&(r.g.pos[:,:6]<.5)
    unsupported=~((evidence[:,6:]<=25)&r.s.spec[:,6:]).any(1)
    return dict(remote=(loc>100),lone=(loc>25)&(raw.sum(1)==1)&unsupported,
                name=(loc>25)&named.any(1),disagree=suspect.any(1)&unsupported,
                border=foreign.any(1)&unsupported,link=foreign.any(1)&suspect.any(1))
def predict(ds,s,old):
    s.q[:,0]=old;s.d[:,0]=np.nan_to_num(geo(old[:,None],s.x),nan=1.e7)
    s.gap=geo(old[:,None],s.q)
    x=context45(ds,s)
    ev=combine(relation(ds,s,x)).diff
    d=distance(s.q)
    strength=(x.region.sum(2)+x.flags.sum(2))/2.
    # An unoccupied region is not a categorical exclusion. Apply this prior
    # only when a city was explicitly claimed or the point is extremely isolated.
    quality=ev@np.array([.05,.20,.40,.25,.10])+.05*strength
    ok=s.valid&(s.gap>25)&(d<=25)&(strength>0)
    active=location_options(s,old)
    for k,gate in active.items():
        for policy,valid in [('rank',ok),('local',ok&(s.gap<750)),('positive',ok&(ev[:,:,2]>0)&(ev[:,:,3:]>=-.05).all(2))]:
            j=np.where(valid,quality,-1e8).argmax(1)
            yield k+'_'+policy,np.where((gate&valid.any(1))[:,None],s.q[s.r.i,j],old)
def screen(ds):
    s,x,old=start(ds)
    outputs=dict(predict(ds,s,old));h=hits(ds,old)
    print(ds,flush=True)
    return {k:np.r_[sum(geo(q,old)>0),(hits(ds,q)-h).sum(0)] for k,q in outputs.items()}
if __name__=='__main__':
    data=[screen(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,3],z[:,1:].sum(1),z[3,1:])
