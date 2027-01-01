"""Reconcile a paid cluster with the geocodes of its direct city descriptions."""
from five49 import *
def archive(ds):
    db=history(ds);b=source(ds)[0]
    table=metadata()['complete' if ds=='disjoint' else ds]
    return np.array([[db.get(key(r),(np.nan,np.nan)) for r in [table[t]['B'],*table[t]['C']]] for t in b.tie])

def update(ds,s,old,loc):
    x=s.r.x[:,:6]
    y=s.r.lex[:,:6]
    local=np.where(np.isfinite(s.r.alt),s.r.alt,np.where(np.isfinite(loc),loc,y))
    raw=geo(x,old[:,None])
    close=geo(s.x[:,12:],old[:,None])
    protected=((close<=25)&(s.weights[:,12:]>0)).any(1)
    for name,p in [('full',local),('donor',np.where(np.isfinite(loc),loc,y)),('lex',y)]:
        gap=geo(old[:,None],p)
        good=(raw<=25)&(gap<=25)
        strength=(geo(p[:,:,None],p[:,None])<=1).sum(2)
        val=np.where(good,strength+1/(1+raw),-1)
        j=val.argmax(1)
        q=p[s.r.i,j]
        ok=good.any(1)&~protected
        for tag,flag in [('all',ok),('multiple',ok&(strength[s.r.i,j]>=2)),('direct',ok&(raw.min(1)<=1))]:
            yield name+'_'+tag,np.where(flag[:,None],q,old)
def examine(ds):
    b=source(ds)[0];m=solve(ds,plan(ds))
    s,x,old=base(ds,m)
    old=accept(s,old,starting_point(ds))[0]
    preds=dict(update(ds,s,old,archive(ds)))
    h=hits(ds,old)
    print(ds,flush=True)
    return {k:np.r_[sum(geo(q,old)>0),(hits(ds,q)-h).sum(0)] for k,q in preds.items()}
if __name__=='__main__':
    data=[examine(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,1],z[:,2],z[:,3:].sum(1))
