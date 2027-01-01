"""Belief-aware action valuation on top of frozen two-stage model."""
from rare import *
from final43 import candidate,controls42,budget,CAP,coordinates
from route43 import components,reprice
from transfer42 import adjust
from robust42 import replay,PRICES

def shifts(ds):
    b=source(ds)[0]
    s=state(ds,np.zeros(len(b.i),int))
    y=fuse(opinions(s))
    pr=project(ds,y)[:,0]
    # Address refinement pays if city more plausible than a precise street.
    address=pr[:,1]-pr[:,0]
    # Extra names could resolve multiple plausible regional alternatives.
    regional=(pr[:,4]-pr[:,2])+y.conflict[:,0,2]
    remote=(1-pr[:,4])*pr[:,2]
    return dict(address=(0,address),regional=(regional,0),
                both=(regional,address),local=(0,pr[:,2]-pr[:,0]),
                ambiguity=(4*remote,0),conflict=(y.conflict[:,0,2],0))

def change(c,v,weight):
    for a,vec in enumerate(v,1):
        if np.ndim(vec):
            c=adjust(c,weight*vec,[a],'belief')
    return reprice(c,np.zeros(2))

def trial(ds):
    b,pos=source(ds)
    old,p=freeze(ds);base=hits(ds,p)
    c=components(ds)
    f=shifts(ds)
    rows={}
    for key in ('baseline',*f):
        for weight in ([0.] if key=='baseline' else [.01,.025]):
            q=change(c,f.get(key,(0,0)),weight)
            m,o=replay(b,pos,q,PRICES,CAP[ds],chunk=256)
            assert budget(m)==CAP[ds]==budget(old)
            if key=='baseline':np.testing.assert_array_equal(m,old)
            rows[key,weight]=np.r_[(m!=old).sum(),(hits(ds,coordinates(ds,m))-base).sum(0)]
    print(ds,'done',flush=True)
    return rows

if __name__=='__main__':
    data=[trial(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,1:].sum(1),z[:,3],z[3,1:])
