"""Use five-sample disagreement to value a query before observing its answer."""
from preserve49 import *
from paired48 import quantify

@lru_cache(None)
def forecast49(ds):
    obs=observe(ds)
    x=obs.pts
    # Compare independently derived positions using the same fixed set of paid views.
    v=dict(cap(obs))['counts']
    stop=starting_point(ds)
    b=source(ds)[0];g=b.P[:,6]
    def distance(a,b):
        d=geo(a,b)
        return np.nan_to_num((1-1/(1+(d[:,None]/RADII[1:])**2)).mean(1),nan=0.)
    innovation=distance(v,obs.med)
    ambiguity=distance(v,stop)
    gap=distance(g,v)-distance(g,stop)
    new_evidence=innovation*ambiguity
    raw_support=(geo(x,v[:,None])<=200).sum(1)
    old_support=(geo(x,stop[:,None])<=200).sum(1)
    split=np.minimum(raw_support,old_support)/2
    return dict(revision=innovation,alternative=ambiguity,
        tie=ambiguity*np.clip(split,0,1),identity=new_evidence,gap=gap,
        contradicted=ambiguity*(raw_support>=old_support))

def revalue(w,score,method):
    # A delta in one terminal action must propagate to the joint state once.
    direct=w.tables.one.copy()
    first={k:v.copy() for k,v in w.first.items()}
    later={k:v.copy() for k,v in w.tables.later.items()}
    # Reward in units of one scale (0.2) times an assumed 5% chance of correction.
    bonus=.01*score
    if method=='N':due=(bonus,0.,bonus)
    elif method=='V':due=(0.,bonus,bonus)
    elif method=='either':due=(bonus,bonus,bonus)
    elif method=='both':due=(0.,0.,bonus)
    elif method=='conflict':due=(bonus,-bonus,0.)
    else:raise KeyError(method)
    for a in (1,2):
        inc=np.broadcast_to(due[a-1],len(score))
        direct[:,a-1]+=inc
        first[a]+=inc[:,None]
        later[a]+=(due[2]-inc)[:,None]
    two=np.column_stack([lower(first[a]+np.maximum(later[a],0),w.p[a],.1) for a in (1,2)])-np.maximum(direct[:,::-1],0)
    return NS(**(vars(w)|dict(first=first,tables=NS(one=direct,two=two,later=later))))

def screen49(ds):
    w=inputs48(ds);b=source(ds)[0]
    masks={}
    for k,s in forecast49(ds).items():
        for method in ('N','V','either','both','conflict'):
            masks[k,method]=solve(ds,revalue(w,s,method))
    m=solve(ds,w);t=evaluation(ds)[0]
    h=t[m,b.i]
    print(ds,flush=True)
    return {k:np.r_[sum(q!=m),(t[q,b.i]-h).sum(0)] for k,q in masks.items()}
if __name__=='__main__':
    data=[screen49(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,3],z[:,1:].sum(1),z[3,1:])
